import argparse
import json
import random
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len


def format_prompt(character, player):
    return f'Character: {character}\nPlayer: {player}\nNPC:'


def encode_example(row, tok):
    bos, eos = (tok.token_to_id(t) for t in ('[BOS]', '[EOS]'))
    prompt = [bos] + tok.encode(format_prompt(row['character'], row['player']), add_special_tokens=False).ids
    answer = tok.encode(' ' + row['response'], add_special_tokens=False).ids + [eos]
    ids = prompt + answer
    if len(ids) > max_seq_len + 1:
        raise ValueError('Dialogue exceeds context window; shorten it: ' + row['player'])
    labels = [-100] * len(prompt) + answer
    return ids[:-1], labels[1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=BASE/'dialogues.jsonl')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--accum', type=int, default=4)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--patience', type=int, default=3)
    a = p.parse_args()
    if min(a.epochs,a.batch_size,a.accum,a.patience)<1 or not 0<a.lr<1: p.error('Invalid training settings')
    torch.manual_seed(42)
    tok = load_tokenizer()
    pad = tok.token_to_id('[PAD]')
    if any(tok.token_to_id(t) is None for t in ('[PAD]','[BOS]','[EOS]')): raise ValueError('Missing special tokens')
    rows = [json.loads(s) for s in a.data.read_text(encoding='utf-8').splitlines() if s.strip()]
    if len(rows)<10: raise ValueError('At least 10 examples required')
    random.Random(42).shuffle(rows)
    examples = [encode_example(r,tok) for r in rows]
    def collate(batch):
        n=max(len(x) for x,y in batch)
        return torch.tensor([x+[pad]*(n-len(x)) for x,y in batch]), torch.tensor([y+[-100]*(n-len(y)) for x,y in batch])
    cut=max(1,int(len(examples)*.9))
    train=DataLoader(examples[:cut],batch_size=a.batch_size,shuffle=True,collate_fn=collate)
    val=DataLoader(examples[cut:],batch_size=a.batch_size,collate_fn=collate)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp=device.type=='cuda'
    model=SimpleDecoderLM(tok.get_vocab_size()).to(device)
    model.load_state_dict(torch.load(BASE/'model_weights.pt',map_location='cpu',weights_only=True))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=amp)
    loss_fn=torch.nn.CrossEntropyLoss(ignore_index=-100,reduction='sum')
    best=float('inf'); bad=0
    for epoch in range(a.epochs):
        model.train(); opt.zero_grad(set_to_none=True)
        total=count=group=0
        for i,(x,y) in enumerate(train):
            n=int((y!=-100).sum()); x,y=x.to(device),y.to(device)
            with torch.amp.autocast(device.type,dtype=torch.float16,enabled=amp):
                loss=loss_fn(model(x).flatten(0,1),y.flatten())
            scaler.scale(loss).backward(); total+=loss.item(); count+=n; group+=n
            if (i+1)%a.accum==0 or i+1==len(train):
                scaler.unscale_(opt)
                for param in model.parameters():
                    if param.grad is not None: param.grad.div_(group)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); group=0
        model.eval(); vtotal=vc=0
        with torch.inference_mode():
            for x,y in val:
                vc+=int((y!=-100).sum()); x,y=x.to(device),y.to(device)
                with torch.amp.autocast(device.type,dtype=torch.float16,enabled=amp):
                    vtotal+=loss_fn(model(x).flatten(0,1),y.flatten()).item()
        score=vtotal/vc
        print(f'Epoch {epoch+1}: train={total/count:.4f} val={score:.4f}',flush=True)
        if score<best:
            best=score; bad=0
            tmp=BASE/'npc_weights.tmp'; torch.save(model.state_dict(),tmp); tmp.replace(BASE/'npc_weights.pt')
        else:
            bad+=1
            if bad>=a.patience: break

if __name__=='__main__': main()
