"""Private process-isolation adapter for the frozen C4 runner."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import runpy
import sys
import traceback

ROOT = Path(__file__).resolve().parent
MODELS = {
    'google/gemma-4-31B-it': ('ParticipantA', 0, '842da3794eaa0b77d5f08bae87a17459d91ff475'),
    'allenai/Olmo-3-7B-Instruct': ('ParticipantB', 1, '6e5971d9eba42665f5bd5a0fcf047f299ce1dccc'),
}


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def serve(connection, factory, spec):
    """Only this spawned process imports its model backend."""
    backend = None
    try:
        backend = factory(spec)
        connection.send({'ready': True})
        while True:
            request = connection.recv()
            assert digest(request['payload']) == request['digest']
            op = request['op']
            if op == 'stop':
                result = None
            elif op == 'seed':
                result = backend.seed(request['payload'])
            elif op == 'inventory':
                result = backend.inventory(request['payload'])
            elif op == 'chat':
                result = backend.chat(**request['payload'])
            else:
                raise ValueError(op)
            connection.send({'seq':request['seq'], 'result':result, 'digest':digest(result)})
            if op == 'stop':
                return
    except BaseException:
        try:
            connection.send({'error':traceback.format_exc()})
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()


class Worker:
    def __init__(self, factory, spec, audit):
        self.spec = spec
        self.audit = audit
        self.seq = 0
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.process = context.Process(target=serve, args=(child, factory, spec))
        self.process.start()
        child.close()
        try:
            assert self.receive().get('ready') is True
        except BaseException:
            self.close()
            raise

    def receive(self):
        while not self.connection.poll(30):
            if not self.process.is_alive():
                raise RuntimeError(f"Worker {self.spec['speaker']} exited before responding")
        response = self.connection.recv()
        if 'error' in response:
            raise RuntimeError(response['error'])
        return response

    def call(self, op, payload):
        self.seq += 1
        request = {'seq':self.seq,'op':op,'payload':payload,'digest':digest(payload)}
        self.connection.send(request)
        response = self.receive()
        assert response['seq'] == self.seq and response['digest'] == digest(response['result'])
        with self.audit.open('a',encoding='utf-8') as stream:
            stream.write(json.dumps({'speaker':self.spec['speaker'],'op':op,'seq':self.seq,
                                      'request_sha256':request['digest'],'response_sha256':response['digest']})+'\n')
        return response['result']

    def close(self):
        if self.process.is_alive():
            try:
                self.connection.send({'seq':self.seq+1,'op':'stop','payload':None,'digest':digest(None)})
                self.process.join(10)
            except (BrokenPipeError, EOFError, OSError):
                pass
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(10)
        self.connection.close()


class GPUBackend:
    def __init__(self, spec):
        # A spawned worker exposes exactly one physical GPU, locally cuda:0.
        os.environ['CUDA_VISIBLE_DEVICES'] = str(spec['gpu'])
        import torch
        from generation import model_utils
        self.torch = torch
        self.model_utils = model_utils
        self.spec = spec
        self.path = Path(spec['evidence']) / spec['speaker']
        self.path.mkdir(exist_ok=False)
        assert torch.cuda.device_count() == 1
        bf16 = runpy.run_path(str(ROOT/'c4-olmo-bf16.py'))
        self.model, self.tokenizer = bf16['load_model'](spec['name'],device='cuda:0',revision=spec['revision'],precision='nf4')
        self.hash_tensor = runpy.run_path(str(ROOT/'probe.py'))['tensor_hash']
        self.inspect_inventory = runpy.run_path(str(ROOT/'probe.py'))['inventory']
        self.initial = self.inventory('initial')
        if spec['speaker'] == 'ParticipantB':
            assert self.initial['hashes'] == json.loads((ROOT/'coherent-inventory.json').read_text())['hashes'], 'OLMo differs from coherent baseline'

    def rng(self):
        return {'python':hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),
                'cpu':self.hash_tensor(self.torch.get_rng_state()),
                'cuda':self.hash_tensor(self.torch.cuda.get_rng_state(0))}

    def seed(self, value):
        random.seed(value)
        self.torch.manual_seed(value)
        self.torch.cuda.manual_seed_all(value)
        state = self.rng()
        (self.path/'seed.json').write_text(json.dumps({'value':value,'state':state},indent=2))
        return state

    def inventory(self, phase):
        torch = self.torch
        model = self.model
        expected = torch.bfloat16 if self.spec['speaker']=='ParticipantB' else torch.float16
        layers = [m for m in model.modules() if type(m).__name__=='Linear4bit']
        assert layers and all(m.compute_dtype==expected for m in layers)
        assert model.dtype==expected
        assert all(str(p.device)=='cuda:0' for p in model.parameters())
        for layer in layers:
            state = layer.weight.quant_state
            assert state.quant_type=='nf4' and state.nested
            for value in state.as_dict(packed=False).values():
                if isinstance(value,torch.Tensor):
                    assert str(value.device)=='cuda:0'
                    if value.is_floating_point():
                        assert torch.isfinite(value).all().item()
        data = self.inspect_inventory(model)
        data.update({'physical_gpu':self.spec['gpu'],'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],
                     'nf4_layers':len(layers),'compute_dtype':str(expected),'model_dtype':str(model.dtype)})
        (self.path/f'{phase}-inventory.json').write_text(json.dumps(data,indent=2))
        if phase!='initial':
            assert data['hashes']==self.initial['hashes'], f'{self.spec["speaker"]} weights/quantization state changed'
        return data

    def chat(self, messages, decoding):
        torch = self.torch
        before = self.rng()
        samples = {'calls':0,'invalid':0,'devices':{}}
        numerical = {'forward_calls':0,'invalid_logits':0,'first_top_tokens':[]}
        tokens = {}
        original = torch.multinomial
        original_generate = self.model.generate

        def inspect_logits(module,args,output):
            logits = output.logits[0,-1]
            numerical['forward_calls'] += 1
            invalid = int((~torch.isfinite(logits)).sum().item())
            numerical['invalid_logits'] += invalid
            if invalid:
                raise RuntimeError(f'{self.spec["speaker"]}: nonfinite next-token logits')
            if numerical['forward_calls']==1:
                tok=getattr(self.tokenizer,'tokenizer',self.tokenizer)
                values,ids = logits.float().topk(10)
                numerical['first_top_tokens']=[{'id':int(i),'token':tok.decode([int(i)]),'logit':float(v)} for i,v in zip(ids.tolist(),values.tolist())]

        def generate(*args,**kwargs):
            inputs=kwargs['input_ids']
            tokens['input_sha256']=self.hash_tensor(inputs)
            tokens['input_count']=inputs.shape[-1]
            output=original_generate(*args,**kwargs)
            new=output[0,inputs.shape[-1]:]
            tokens['generated_sha256']=self.hash_tensor(new)
            tokens['generated_ids']=new.tolist()
            return output

        def sample(probability,*args,**kwargs):
            samples['calls'] += 1
            device = str(probability.device)
            samples['devices'][device] = samples['devices'].get(device,0)+1
            if not torch.isfinite(probability).all().item() or (probability<0).any().item():
                samples['invalid'] += 1
                raise RuntimeError(f'{self.spec["speaker"]}: invalid sampling probabilities')
            assert device=='cuda:0'
            return original(probability,*args,**kwargs)

        torch.multinomial = sample
        self.model.generate = generate
        hook = self.model.register_forward_hook(inspect_logits)
        response = None
        try:
            response = self.model_utils.chat(self.model,self.tokenizer,messages,**decoding)
            return response
        finally:
            hook.remove()
            torch.multinomial = original
            self.model.generate = original_generate
            with (self.path/'generation-audit.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps({'messages_sha256':digest(messages),'decoding_sha256':digest(decoding),
                                          'rng_before':before,'rng_after':self.rng(),'sampling':samples,
                                          'numerical':numerical,'tokens':tokens,
                                          'result_sha256':digest(response) if response is not None else None})+'\n')


def main():
    from generation import generate_c4, model_utils, runner
    evidence = ROOT/'worker-evidence'
    evidence.mkdir(exist_ok=False)
    workers = {}
    original_seed = runner.seed_conversation
    bf16 = runpy.run_path(str(ROOT/'c4-olmo-bf16.py'))

    def load_model(name, *args, **kwargs):
        speaker,gpu,revision = MODELS[name]
        assert not args and kwargs=={'device':f'cuda:{gpu}','revision':revision,'precision':'nf4'}
        spec={'speaker':speaker,'gpu':gpu,'revision':revision,'name':name,'evidence':str(evidence)}
        worker=Worker(GPUBackend,spec,evidence/'ipc.jsonl')
        workers[name]=worker
        return worker, None

    def chat(worker, unused_tokenizer, messages, **kwargs):
        return worker.call('chat',{'messages':messages,'decoding':kwargs})

    def seed_conversation(job,args,cno):
        value=original_seed(job,args,cno)
        for worker in workers.values():
            worker.call('seed',value)
        return value

    def decoding(args):
        return dict(bf16['decoding'](args), model_process_isolation='one process per physical GPU')

    model_utils.load_model=load_model
    model_utils.chat=chat
    runner.seed_conversation=seed_conversation
    generate_c4.turnwise_decoding=decoding
    try:
        generate_c4.main(sys.argv[1:])
        for worker in workers.values():
            worker.call('inventory','final')
    finally:
        for worker in workers.values():
            worker.close()


if __name__=='__main__':
    main()
