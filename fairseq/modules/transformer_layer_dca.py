# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from typing import Dict, List, Optional

import os
import torch
import torch.nn as nn
from fairseq import utils
from fairseq.modules import LayerNorm, MultiheadAttention
from fairseq.modules.fairseq_dropout import FairseqDropout
from fairseq.modules.quant_noise import quant_noise
from torch import Tensor
from fairseq.modules.selective_attention import SelectiveAttention
import wandb
import torch.distributed as dist
import torch.nn.functional as F

class TransformerEncoderLayer(nn.Module):
    """Encoder layer block.

    In the original paper each operation (multi-head attention or FFN) is
    postprocessed with: `dropout -> add residual -> layernorm`. In the
    tensor2tensor code they suggest that learning is more robust when
    preprocessing each layer with layernorm and postprocessing with:
    `dropout -> add residual`. We default to the approach in the paper, but the
    tensor2tensor approach can be enabled by setting
    *args.encoder_normalize_before* to ``True``.

    Args:
        args (argparse.Namespace): parsed command-line arguments
    """

    def __init__(self, args):
        super().__init__()
        self.embed_dim = args.encoder_embed_dim
        self.quant_noise = getattr(args, "quant_noise_pq", 0)
        self.quant_noise_block_size = getattr(args, "quant_noise_pq_block_size", 8)
        self.self_attn = self.build_self_attention(self.embed_dim, args)
        self.self_attn_layer_norm = LayerNorm(self.embed_dim)
        self.dropout_module = FairseqDropout(
            args.dropout, module_name=self.__class__.__name__
        )
        self.activation_fn = utils.get_activation_fn(
            activation=getattr(args, "activation_fn", "relu")
        )
        activation_dropout_p = getattr(args, "activation_dropout", 0)
        if activation_dropout_p == 0:
            # for backwards compatibility with models that use args.relu_dropout
            activation_dropout_p = getattr(args, "relu_dropout", 0)
        self.activation_dropout_module = FairseqDropout(
            float(activation_dropout_p), module_name=self.__class__.__name__
        )
        self.normalize_before = args.encoder_normalize_before
        self.fc1 = self.build_fc1(
            self.embed_dim,
            args.encoder_ffn_embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )
        self.fc2 = self.build_fc2(
            args.encoder_ffn_embed_dim,
            self.embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )

        self.final_layer_norm = LayerNorm(self.embed_dim)

    def build_fc1(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(
            nn.Linear(input_dim, output_dim), p=q_noise, block_size=qn_block_size
        )

    def build_fc2(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(
            nn.Linear(input_dim, output_dim), p=q_noise, block_size=qn_block_size
        )

    def build_self_attention(self, embed_dim, args):
        return MultiheadAttention(
            embed_dim,
            args.encoder_attention_heads,
            dropout=args.attention_dropout,
            self_attention=True,
            q_noise=self.quant_noise,
            qn_block_size=self.quant_noise_block_size,
        )

    def residual_connection(self, x, residual):
        return residual + x

    def upgrade_state_dict_named(self, state_dict, name):
        """
        Rename layer norm states from `...layer_norms.0.weight` to
        `...self_attn_layer_norm.weight` and `...layer_norms.1.weight` to
        `...final_layer_norm.weight`
        """
        layer_norm_map = {"0": "self_attn_layer_norm", "1": "final_layer_norm"}
        for old, new in layer_norm_map.items():
            for m in ("weight", "bias"):
                k = "{}.layer_norms.{}.{}".format(name, old, m)
                if k in state_dict:
                    state_dict["{}.{}.{}".format(name, new, m)] = state_dict[k]
                    del state_dict[k]

    def forward(self, x, encoder_padding_mask, attn_mask: Optional[Tensor] = None):
        """
        Args:
            x (Tensor): input to the layer of shape `(seq_len, batch, embed_dim)`
            encoder_padding_mask (ByteTensor): binary ByteTensor of shape
                `(batch, seq_len)` where padding elements are indicated by ``1``.
            attn_mask (ByteTensor): binary tensor of shape `(tgt_len, src_len)`,
                where `tgt_len` is the length of output and `src_len` is the
                length of input, though here both are equal to `seq_len`.
                `attn_mask[tgt_i, src_j] = 1` means that when calculating the
                embedding for `tgt_i`, we exclude (mask out) `src_j`. This is
                useful for strided self-attention.

        Returns:
            encoded output of shape `(seq_len, batch, embed_dim)`
        """
        # anything in original attn_mask = 1, becomes -1e8
        # anything in original attn_mask = 0, becomes 0
        # Note that we cannot use -inf here, because at some edge cases,
        # the attention weight (before softmax) for some padded element in query
        # will become -inf, which results in NaN in model parameters
        if attn_mask is not None:
            attn_mask = attn_mask.masked_fill(attn_mask.to(torch.bool), -1e8)

        residual = x
        if self.normalize_before:
            x = self.self_attn_layer_norm(x)
        x, _ = self.self_attn(
            query=x,
            key=x,
            value=x,
            key_padding_mask=encoder_padding_mask,
            attn_mask=attn_mask,
        )
        x = self.dropout_module(x)
        x = self.residual_connection(x, residual)
        if not self.normalize_before:
            x = self.self_attn_layer_norm(x)

        residual = x
        if self.normalize_before:
            x = self.final_layer_norm(x)

        x = self.activation_fn(self.fc1(x))
        x = self.activation_dropout_module(x)
        x = self.fc2(x)
        x = self.dropout_module(x)
        x = self.residual_connection(x, residual)
        if not self.normalize_before:
            x = self.final_layer_norm(x)
        return x


class TransformerDecoderLayer(nn.Module):
    """Decoder layer block.

    In the original paper each operation (multi-head attention, encoder
    attention or FFN) is postprocessed with: `dropout -> add residual ->
    layernorm`. In the tensor2tensor code they suggest that learning is more
    robust when preprocessing each layer with layernorm and postprocessing with:
    `dropout -> add residual`. We default to the approach in the paper, but the
    tensor2tensor approach can be enabled by setting
    *args.decoder_normalize_before* to ``True``.

    Args:
        args (argparse.Namespace): parsed command-line arguments
        no_encoder_attn (bool, optional): whether to attend to encoder outputs
            (default: False).
    """

    def __init__(
        self, args, no_encoder_attn=False, add_bias_kv=False, add_zero_attn=False
    ):
        super().__init__()
        self.embed_dim = args.decoder_embed_dim
        self.dropout_module = FairseqDropout(
            args.dropout, module_name=self.__class__.__name__
        )
        self.quant_noise = getattr(args, "quant_noise_pq", 0)
        self.quant_noise_block_size = getattr(args, "quant_noise_pq_block_size", 8)
        
        #add for log lambda in wandb & test
        self.lambda_log = []
        self.cross_self_attention = getattr(args, "cross_self_attention", False)

        self.self_attn = self.build_self_attention(
            self.embed_dim,
            args,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
        )

        self.activation_fn = utils.get_activation_fn(
            activation=str(args.activation_fn)
            if getattr(args, "activation_fn", None) is not None
            else "relu"
        )
        activation_dropout_p = getattr(args, "activation_dropout", 0)
        if activation_dropout_p == 0:
            # for backwards compatibility with models that use args.relu_dropout
            activation_dropout_p = getattr(args, "relu_dropout", 0)
        self.activation_dropout_module = FairseqDropout(
            float(activation_dropout_p), module_name=self.__class__.__name__
        )
        self.normalize_before = args.decoder_normalize_before

        # use layerNorm rather than FusedLayerNorm for exporting.
        # char_inputs can be used to determint this.
        # TODO  remove this once we update apex with the fix
        export = getattr(args, "char_inputs", False)
        self.self_attn_layer_norm = LayerNorm(self.embed_dim, export=export)

        if no_encoder_attn:
            self.encoder_attn = None
            self.encoder_attn_layer_norm = None
        else:
            self.encoder_attn = self.build_encoder_attention(self.embed_dim, args)
            self.encoder_attn_layer_norm = LayerNorm(self.embed_dim, export=export)

        self.fc1 = self.build_fc1(
            self.embed_dim,
            args.decoder_ffn_embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )
        self.fc2 = self.build_fc2(
            args.decoder_ffn_embed_dim,
            self.embed_dim,
            self.quant_noise,
            self.quant_noise_block_size,
        )

        self.final_layer_norm = LayerNorm(self.embed_dim, export=export)
        self.need_attn = True

        self.onnx_trace = False

        # self.image_attn_layer_norm = LayerNorm(self.embed_dim, export=export)        
        
        self.image_encoder_attn = self.build_encoder_attention(self.embed_dim, args)
        
        #shared_query
        self.image_encoder_attn.q_proj.weight = self.encoder_attn.q_proj.weight
        if self.encoder_attn.q_proj.bias is not None:
            self.image_encoder_attn.q_proj.bias = self.encoder_attn.q_proj.bias
        
        self.gate = nn.Linear(2*self.embed_dim,self.embed_dim)

        self.param = nn.Parameter(torch.tensor(0.5))

        self.entropy_fc1 = nn.Linear(2,5)
        self.entropy_fc2 = nn.Linear(5,2)


    def build_fc1(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(nn.Linear(input_dim, output_dim), q_noise, qn_block_size)

    def build_fc2(self, input_dim, output_dim, q_noise, qn_block_size):
        return quant_noise(nn.Linear(input_dim, output_dim), q_noise, qn_block_size)

    def build_self_attention(
        self, embed_dim, args, add_bias_kv=False, add_zero_attn=False
    ):
        return MultiheadAttention(
            embed_dim,
            args.decoder_attention_heads,
            dropout=args.attention_dropout,
            add_bias_kv=add_bias_kv,
            add_zero_attn=add_zero_attn,
            self_attention=not getattr(args, "cross_self_attention", False),
            q_noise=self.quant_noise,
            qn_block_size=self.quant_noise_block_size,
        )

    def build_encoder_attention(self, embed_dim, args):
        return MultiheadAttention(
            embed_dim,
            args.decoder_attention_heads,
            kdim=getattr(args, "encoder_embed_dim", None),
            vdim=getattr(args, "encoder_embed_dim", None),
            dropout=args.attention_dropout,
            encoder_decoder_attention=True,
            q_noise=self.quant_noise,
            qn_block_size=self.quant_noise_block_size,
        )

    def prepare_for_onnx_export_(self):
        self.onnx_trace = True

    def residual_connection(self, x, residual):
        return residual + x

    def forward(
        self,
        x,
        encoder_out: Optional[torch.Tensor] = None,
        encoder_padding_mask: Optional[torch.Tensor] = None,
        image_feat: Optional[torch.Tensor] = None,
        incremental_state: Optional[Dict[str, Dict[str, Optional[Tensor]]]] = None,
        prev_self_attn_state: Optional[List[torch.Tensor]] = None,
        prev_attn_state: Optional[List[torch.Tensor]] = None,
        self_attn_mask: Optional[torch.Tensor] = None,
        self_attn_padding_mask: Optional[torch.Tensor] = None,
        need_attn: bool = False,
        need_head_weights: bool = False,
        
        #code for graph lambda in wandb
        mask_name: Optional[str] = None,
    ):
        """
        Args:
            x (Tensor): input to the layer of shape `(seq_len, batch, embed_dim)`
            encoder_padding_mask (ByteTensor, optional): binary
                ByteTensor of shape `(batch, src_len)` where padding
                elements are indicated by ``1``.
            need_attn (bool, optional): return attention weights
            need_head_weights (bool, optional): return attention weights
                for each head (default: return average over heads).

        Returns:
            encoded output of shape `(seq_len, batch, embed_dim)`
        """
        if need_head_weights:
            need_attn = True

        residual = x # dT x B x C
        if self.normalize_before:
            x = self.self_attn_layer_norm(x)
        if prev_self_attn_state is not None:
            prev_key, prev_value = prev_self_attn_state[:2]
            saved_state: Dict[str, Optional[Tensor]] = {
                "prev_key": prev_key,
                "prev_value": prev_value,
            }
            if len(prev_self_attn_state) >= 3:
                saved_state["prev_key_padding_mask"] = prev_self_attn_state[2]
            assert incremental_state is not None
            self.self_attn._set_input_buffer(incremental_state, saved_state)
        _self_attn_input_buffer = self.self_attn._get_input_buffer(incremental_state)
        if self.cross_self_attention and not (
            incremental_state is not None
            and _self_attn_input_buffer is not None
            and "prev_key" in _self_attn_input_buffer
        ):
            if self_attn_mask is not None:
                assert encoder_out is not None
                self_attn_mask = torch.cat(
                    (x.new_zeros(x.size(0), encoder_out.size(0)), self_attn_mask), dim=1
                )
            if self_attn_padding_mask is not None:
                if encoder_padding_mask is None:
                    assert encoder_out is not None
                    encoder_padding_mask = self_attn_padding_mask.new_zeros(
                        encoder_out.size(1), encoder_out.size(0)
                    )
                self_attn_padding_mask = torch.cat(
                    (encoder_padding_mask, self_attn_padding_mask), dim=1
                )
            assert encoder_out is not None
            y = torch.cat((encoder_out, x), dim=0)
        else:
            y = x # dT x B x C

        x, attn = self.self_attn(
            query=x,
            key=y,
            value=y,
            key_padding_mask=self_attn_padding_mask,
            incremental_state=incremental_state,
            need_weights=False,
            attn_mask=self_attn_mask,
        )  # dT x B x C

        x = self.dropout_module(x) # dT x B x C
        x = self.residual_connection(x, residual) # dT x B x C
        if not self.normalize_before:
            x = self.self_attn_layer_norm(x) # dT x B x C
            
        '''---------------------------- Cross Attn. ------------------------------'''

        if self.encoder_attn is not None and encoder_out is not None:
            residual = x
            if self.normalize_before:
                x = self.encoder_attn_layer_norm(x)
            if prev_attn_state is not None:
                prev_key, prev_value = prev_attn_state[:2]
                saved_state: Dict[str, Optional[Tensor]] = {
                    "prev_key": prev_key,
                    "prev_value": prev_value,
                }
                if len(prev_attn_state) >= 3:
                    saved_state["prev_key_padding_mask"] = prev_attn_state[2]
                assert incremental_state is not None
                self.encoder_attn._set_input_buffer(incremental_state, saved_state)

            x_img, i_attn = self.image_encoder_attn(
                query=x,
                key=image_feat,
                value=image_feat,
                key_padding_mask=None,
                incremental_state=incremental_state,
                static_kv=True,
                need_head_weights=False,
            )
            
            # x_img, i_attn = self.selective_attns(
            #     query=x, # dT x B x C
            #     key=image_feat, # iT x B x iC
            #     value=image_feat, # iT x B x iC
            #     key_padding_mask=None,
            # ) # dT x B x C , B x dT x iT

            x_img = self.dropout_module(x_img)  # dT x B x C
            # x_img = self.residual_connection(x_img, residual)  # dT x B x C
            # if not self.normalize_before:
            #     x_img = self.encoder_attn_layer_norm(x_img)  # dT x B x C

            x_text, t_attn = self.encoder_attn(
                query=x, # dT x B x C
                key=encoder_out, # eT x B x C
                value=encoder_out, # eT x B x C
                key_padding_mask=encoder_padding_mask,
                incremental_state=incremental_state,
                static_kv=True,
                need_head_weights=False,
            )  # dT x B x C , B x dT x eT

            x_text = self.dropout_module(x_text) # dT x B x C
            # x_text = self.residual_connection(x_text, residual) # dT x B x C
            # if not self.normalize_before:
            #     x_text = self.encoder_attn_layer_norm(x_text) # dT x B x C

            Model_Variation = os.getenv("MODEL_VARIATION_ENV", "sum")
            
            #sum
            if(Model_Variation == "sum"):
                x = x_text + x_img
            
            #0.5 sum
            if(Model_Variation == "0.5_sum"):
                x = 0.5*x_text + 0.5*x_img
            
            #learnable lambda
            if(Model_Variation == "learnable_lambda"):
                lambda_value = torch.sigmoid(self.param)
                x = (1-lambda_value)*x_text + lambda_value*x_img
                lambda_scalar = lambda_value.item()
                if self.training:
                    if not dist.is_initialized() or dist.get_rank() == 0:
                        wandb.log({f"img_lambda/{mask_name}": lambda_scalar})
                        wandb.log({f"text_lambda/{mask_name}": (1 - lambda_scalar)})
                self.lambda_log.append(lambda_scalar)
            
            # lamda tensor (gated_fusion)
            if(Model_Variation == "gated_fusion"):
                merge = torch.cat([x_img,x_text], dim=-1) # dT x B x 2*C
                lamda = torch.sigmoid(self.gate(merge)) # dT x B x C
                x = (1-lamda)*x_text + lamda*x_img # dT x B x C
                lambda_img = lamda.mean().item()
                lambda_txt = 1 - lambda_img
                if self.training:
                    if not dist.is_initialized() or dist.get_rank() == 0:
                        wandb.log({f"img_lambda/{mask_name}": lambda_img})
                        wandb.log({f"text_lambda/{mask_name}": lambda_txt})
                self.lambda_log.append(lambda_img)

            # entropy
            if(Model_Variation == "learnable_entropy"):
                img_entropy = -(i_attn * torch.log(i_attn + 1e-12)).sum(dim=-1) # B x dT
                txt_entropy = -(t_attn * torch.log(t_attn + 1e-12)).sum(dim=-1) # B x dT
                img_entropy = img_entropy / torch.log(torch.tensor(i_attn.size(-1), device=i_attn.device)) # B x dT
                txt_entropy = txt_entropy / torch.log(torch.tensor(t_attn.size(-1), device=t_attn.device)) # B x dT
                lamda = img_entropy / (txt_entropy + img_entropy) # B x dT
                lamda = lamda.transpose(0,1).unsqueeze(-1)# dT x B x 1
                x = (1-lamda)*x_text + lamda*x_img # dT x B x C
                lambda_img = lamda.mean().item()
                lambda_txt = (1 - lamda).mean().item()
                if self.training:
                    if not dist.is_initialized() or dist.get_rank() == 0:
                        wandb.log({f"img_lambda/{mask_name}": lambda_img})
                        wandb.log({f"text_lambda/{mask_name}": lambda_txt})
                self.lambda_log.append(lambda_img)

                
            # entropy MLP
            if(Model_Variation == "entropy_MLP"):
                # 1. keep the attention weights away from 0 and 1 (prevents NaN)
                # use an eps of about 1e-9, a little larger than 1e-12,
                # or clamp as below
                i_attn_safe = i_attn.clamp(min=1e-9, max=1.0)
                t_attn_safe = t_attn.clamp(min=1e-9, max=1.0)

                # 2. entropy
                img_entropy = -(i_attn_safe * torch.log(i_attn_safe)).sum(dim=-1) # B x dT
                txt_entropy = -(t_attn_safe * torch.log(t_attn_safe)).sum(dim=-1) # B x dT

                # 3. normalise by the maximum entropy
                # log(1) = 0 when i_attn.size(-1) is 1, which would divide by zero
                img_denom = torch.log(torch.tensor(float(i_attn.size(-1)), device=i_attn.device)).clamp(min=1e-9)
                txt_denom = torch.log(torch.tensor(float(t_attn.size(-1)), device=t_attn.device)).clamp(min=1e-9)
                
                img_entropy = img_entropy / img_denom
                txt_entropy = txt_entropy / txt_denom

                # 4. reshape and apply the MLP
                img_entropy = img_entropy.transpose(0,1) # dT x B
                txt_entropy = txt_entropy.transpose(0,1) # dT x B
                
                # stack the inputs
                entropy_input = torch.stack([img_entropy, txt_entropy], dim=-1)
                
                # MLP
                hidden = self.activation_fn(self.entropy_fc1(entropy_input))
                lamda = self.entropy_fc2(hidden) # dT x B x 2
                
                # the softmax gives the two weights
                lamda = F.softmax(lamda, dim=-1)
                
                t_lamda = lamda[:, :, 0].unsqueeze(-1) 
                i_lamda = lamda[:, :, 1].unsqueeze(-1)

                # fusion
                x = t_lamda * x_text + i_lamda * x_img
                
                lambda_i = i_lamda.mean().item()
                lambda_t = t_lamda.mean().item()
                if self.training:
                    if not dist.is_initialized() or dist.get_rank() == 0:
                        wandb.log({f"img_lambda/{mask_name}": lambda_i})
                        wandb.log({f"text_lambda/{mask_name}": lambda_t})
                self.lambda_log.append(lambda_i)
                
            x = self.residual_connection(x, residual) # dT x B x C
            if not self.normalize_before:
                x = self.self_attn_layer_norm(x) # dT x B x C
                
        '''---------------------------- FFN & Norm ------------------------------'''

        residual = x
        if self.normalize_before:
            x = self.final_layer_norm(x)

        x = self.activation_fn(self.fc1(x)) # dT x B x 2*C
        x = self.activation_dropout_module(x) # dT x B x 2*C
        x = self.fc2(x) # dT x B x C
        x = self.dropout_module(x) # dT x B x C
        x = self.residual_connection(x, residual) # dT x B x C
        if not self.normalize_before:
            x = self.final_layer_norm(x) # dT x B x C
        if self.onnx_trace and incremental_state is not None:
            saved_state = self.self_attn._get_input_buffer(incremental_state)
            assert saved_state is not None
            if self_attn_padding_mask is not None:
                self_attn_state = [
                    saved_state["prev_key"],
                    saved_state["prev_value"],
                    saved_state["prev_key_padding_mask"],
                ]
            else:
                self_attn_state = [saved_state["prev_key"], saved_state["prev_value"]]
            return x, None, self_attn_state
        return x, None, None

    def make_generation_fast_(self, need_attn: bool = False, **kwargs):
        self.need_attn = need_attn


def Linear(in_features, out_features, bias=True):
    m = nn.Linear(in_features, out_features, bias)
    nn.init.xavier_uniform_(m.weight)
    if bias:
        nn.init.constant_(m.bias, 0.0)
    return m
