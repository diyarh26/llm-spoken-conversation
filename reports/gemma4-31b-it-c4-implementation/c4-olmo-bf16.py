"""Private C4 correction: OLMo NF4 with BF16 compute and nonquantized tensors."""
import functools
import json
from pathlib import Path
import sys
import torch
from generation import model_utils
from generation import generate_c4

original_load = model_utils.load_model
original_config = model_utils.BitsAndBytesConfig
original_causal = model_utils.AutoModelForCausalLM
original_decoding = generate_c4.turnwise_decoding

def load_model(name,*args,**kwargs):
    if name != "allenai/Olmo-3-7B-Instruct":
        return original_load(name,*args,**kwargs)
    assert kwargs.get("precision")=="nf4"
    def config(*a,**kw):
        assert kw["load_in_4bit"] and kw["bnb_4bit_quant_type"]=="nf4" and kw["bnb_4bit_use_double_quant"]
        kw["bnb_4bit_compute_dtype"]=torch.bfloat16
        return original_config(*a,**kw)
    class BF16Loader:
        @staticmethod
        def from_pretrained(*a,**kw):
            kw["dtype"]=torch.bfloat16
            return original_causal.from_pretrained(*a,**kw)
    model_utils.BitsAndBytesConfig=config
    model_utils.AutoModelForCausalLM=BF16Loader
    try:
        model,tok=original_load(name,*args,**kwargs)
    finally:
        model_utils.BitsAndBytesConfig=original_config
        model_utils.AutoModelForCausalLM=original_causal
    layers=[m for m in model.modules() if type(m).__name__=="Linear4bit"]
    assert layers and all(m.compute_dtype==torch.bfloat16 for m in layers)
    assert model.dtype == torch.bfloat16
    print(json.dumps({"model":name,"compute_dtype":"bfloat16","nonquantized_dtype":str(model.dtype),"nf4_layers":len(layers)}),flush=True)
    return model,tok

def decoding(args):
    return dict(original_decoding(args),speaker_precision={"ParticipantA":{"quantization":"nf4","compute_dtype":"float16","nonquantized_dtype":"float16"},"ParticipantB":{"quantization":"nf4","compute_dtype":"bfloat16","nonquantized_dtype":"bfloat16"}})

def install():
    model_utils.load_model=load_model
    generate_c4.turnwise_decoding=decoding

if __name__=="__main__":
    install()
    generate_c4.main(sys.argv[1:])
