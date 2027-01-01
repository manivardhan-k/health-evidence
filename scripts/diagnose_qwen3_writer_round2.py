"""Compare the answerability decision in the training runtime across two prompt endings."""
import json
from pathlib import Path
import mlx.core as mx
from mlx_lm import load, generate

ROOT=Path('artifacts/qwen3-writer-round2')
BASE=Path('artifacts/qwen3-writer-lora/base')
CASES=('T001','T012','V001','V003','V006','V012','V016','V018','H05','H14','H30')


def main():
    mx.set_cache_limit(512*1024**2)
    out=ROOT/'diagnostic-mlx.json'
    results=[]
    for arm,adapter in [('base',None),('round2',str(ROOT/'adapter'))]:
        model,tok=load(str(BASE),adapter_path=adapter)
        model.eval()
        for c in CASES:
            ctx=json.loads((ROOT/'contexts'/f'{c}.json').read_text());messages=ctx['contract']['messages']
            original=tok.apply_chat_template(messages,tokenize=False,enable_thinking=False,add_generation_prompt=True)
            for boundary,prompt in [('training',original),('bare',original.removesuffix('<think>\n\n</think>\n\n'))]:
                positive=tok.encode(prompt+'{"answerable": true',add_special_tokens=False);negative=tok.encode(prompt+'{"answerable": false',add_special_tokens=False)
                assert positive[:-1]==negative[:-1] and positive[-1]!=negative[-1]
                logits=model(mx.array([positive[:-1]]))[0,-1].astype(mx.float32)
                row={'case':c,'arm':arm,'expected':bool(ctx['findings']),'boundary':boundary,'prompt_tail':repr(prompt[-44:]),'true_minus_false_logit':round(float(logits[positive[-1]]-logits[negative[-1]]),3)}
                if arm=='round2' and c in {'V001','H05','H30'} and boundary=='training':
                    row['greedy_output']=generate(model,tok,prompt=prompt,max_tokens=220,verbose=False)
                results.append(row); out.write_text(json.dumps(results,indent=2)+'\n')
            print(arm,c,flush=True)
        del model,tok; mx.clear_cache()

if __name__=='__main__':main()
