import argparse
import math
import torch
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len

@torch.inference_mode()
def generate_text(model, tokenizer, prompt, max_new_tokens=200, temperature=.4,
                  top_k=40, top_p=.9, repetition_penalty=1.2, stream=False):
    if max_new_tokens<0 or not math.isfinite(temperature) or temperature<0 or top_k<0 or not 0<top_p<=1 or not math.isfinite(repetition_penalty) or repetition_penalty<1:
        raise ValueError('Invalid generation settings')
    device=next(model.parameters()).device
    bos,eos=tokenizer.token_to_id('[BOS]'),tokenizer.token_to_id('[EOS]')
    ids=[bos]+tokenizer.encode(prompt).ids
    blocked=[tokenizer.token_to_id(t) for t in ('[PAD]','[UNK]','[BOS]')]
    # DecodeStream handles byte fragments and whitespace without adding spaces.
    if stream:
        from tokenizers.decoders import DecodeStream
        decoder=DecodeStream(skip_special_tokens=True)
        for token in ids:
            part=decoder.step(tokenizer,token)
            if part: print(part,end='',flush=True)
    for _ in range(max_new_tokens):
        x=torch.tensor([ids[-max_seq_len:]],device=device)
        logits=model(x,last_only=True)[0,-1].float()
        seen=list(set(ids[-max_seq_len:]))
        scores=logits[seen]
        logits[seen]=torch.where(scores<0,scores*repetition_penalty,scores/repetition_penalty)
        logits[blocked]=-torch.inf
        if temperature==0: token=int(logits.argmax())
        else:
            logits/=temperature
            if top_k:
                threshold=logits.topk(min(top_k,logits.numel())).values[-1]
                logits.masked_fill_(logits<threshold,-torch.inf)
            if top_p<1:
                values,indices=logits.sort(descending=True)
                cumulative=values.softmax(-1).cumsum(-1)
                remove=cumulative>top_p
                remove[1:]=remove[:-1].clone(); remove[0]=False
                logits[indices[remove]]=-torch.inf
            token=int(torch.multinomial(logits.softmax(-1),1))
        if token==eos: break
        ids.append(token)
        if stream:
            part=decoder.step(tokenizer,token)
            if part: print(part,end='',flush=True)
    return tokenizer.decode(ids)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('prompt'); p.add_argument('--tokens',type=int,default=200)
    p.add_argument('--temperature',type=float,default=.8); p.add_argument('--top-k',type=int,default=40)
    p.add_argument('--top-p',type=float,default=.95); p.add_argument('--repetition-penalty',type=float,default=1.2)
    p.add_argument('--no-stream',action='store_true'); a=p.parse_args()
    tok=load_tokenizer(); device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SimpleDecoderLM(tok.get_vocab_size()).to(device)
    model.load_state_dict(torch.load(BASE/'model_weights.pt',map_location='cpu',weights_only=True)); model.eval()
    result=generate_text(model,tok,a.prompt,a.tokens,a.temperature,a.top_k,a.top_p,a.repetition_penalty,not a.no_stream)
    if a.no_stream: print(result)
    else: print()

if __name__=='__main__': main()
