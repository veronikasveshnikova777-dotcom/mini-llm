import argparse
import torch
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len
from finetune import format_prompt

class NPC:
    def __init__(self):
        self.tokenizer=load_tokenizer()
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model=SimpleDecoderLM(self.tokenizer.get_vocab_size()).to(self.device)
        self.model.load_state_dict(torch.load(BASE/'npc_weights.pt',map_location='cpu',weights_only=True))
        self.model.eval()

    @torch.inference_mode()
    def reply(self, character, player, max_new_tokens=60, temperature=.7, top_k=40):
        if max_new_tokens<1 or temperature<0 or top_k<0: raise ValueError('Invalid generation settings')
        tok=self.tokenizer
        bos,eos=[tok.token_to_id(t) for t in ('[BOS]','[EOS]')]
        ids=[bos]+tok.encode(format_prompt(character,player),add_special_tokens=False).ids
        if len(ids)>=max_seq_len: raise ValueError('Prompt too long')
        answer=[]
        blocked=[tok.token_to_id(t) for t in ('[PAD]','[UNK]','[BOS]')]
        blocked=[i for i in blocked if i is not None]
        for _ in range(min(max_new_tokens,max_seq_len-len(ids)+1)):
            x=torch.tensor([ids+answer],device=self.device)
            logits=self.model(x,last_only=True)[0,-1].float()
            logits[blocked]=-torch.inf
            if temperature==0: token=int(logits.argmax())
            else:
                logits/=temperature
                if top_k:
                    threshold=logits.topk(min(top_k,logits.numel())).values[-1]
                    logits.masked_fill_(logits<threshold,-torch.inf)
                token=int(torch.multinomial(logits.softmax(-1),1))
            if token==eos: break
            answer.append(token)
        return tok.decode(answer).strip()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--character',default='Гермиона')
    p.add_argument('--tokens',type=int,default=100); p.add_argument('--temperature',type=float,default=.5)
    p.add_argument('question',nargs='?'); a=p.parse_args(); npc=NPC()
    def reply(q): print(npc.reply(a.character,q,a.tokens,a.temperature))
    if a.question: reply(a.question); return
    while True:
        try: q=input('Player: ').strip()
        except (EOFError,KeyboardInterrupt): break
        if q.lower() in ('/quit','/exit'): break
        if q: reply(q)

if __name__=='__main__': main()
