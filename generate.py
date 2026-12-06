import argparse
import base64
import math
import subprocess
import sys
import torch
from llm import BASE, SimpleDecoderLM, load_tokenizer, max_seq_len

def speak_windows(text):
    if sys.platform != 'win32':
        raise RuntimeError('Windows text-to-speech is only available on Windows')
    script = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$synthType = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows,ContentType=WindowsRuntime]
$voice = $synthType::AllVoices | Where-Object {
    $_.DisplayName -eq 'Microsoft Pavel' -and $_.Language -like 'ru-*'
} | Select-Object -First 1
if (-not $voice) { throw 'The Microsoft Pavel Russian Windows voice is not installed.' }
$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer
$stream = $null
$reader = $null
$memory = $null
$player = $null
try {
    $synth.Voice = $voice
    $encoded = [Console]::In.ReadToEnd()
    $text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($encoded))
    $streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows,ContentType=WindowsRuntime]
    $asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
        $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    if (-not $asTask) { throw 'Windows Runtime async support is unavailable.' }
    $operation = $synth.SynthesizeTextToStreamAsync($text)
    $task = $asTask.MakeGenericMethod($streamType).Invoke($null,@($operation))
    $stream = $task.GetAwaiter().GetResult()
    $reader = New-Object Windows.Storage.Streams.DataReader($stream.GetInputStreamAt(0))
    $loadTask = $asTask.MakeGenericMethod([uint32]).Invoke($null,@($reader.LoadAsync([uint32]$stream.Size)))
    $null = $loadTask.GetAwaiter().GetResult()
    $bytes = New-Object byte[] ([int]$stream.Size)
    $reader.ReadBytes($bytes)
    $memory = New-Object System.IO.MemoryStream(,$bytes)
    $player = New-Object System.Media.SoundPlayer($memory)
    $player.PlaySync()
}
finally {
    if ($player) { $player.Dispose() }
    if ($memory) { $memory.Dispose() }
    if ($reader) { $reader.Dispose() }
    if ($stream) { $stream.Dispose() }
    $synth.Dispose()
}
"""
    try:
        result = subprocess.run(
            ['powershell.exe', '-NoLogo', '-NoProfile', '-NonInteractive', '-Command', script],
            input=base64.b64encode(text.encode('utf-8')).decode('ascii'),
            capture_output=True, text=True, encoding='utf-8', errors='replace',
        )
    except FileNotFoundError as e:
        raise RuntimeError('Windows PowerShell was not found') from e
    if result.returncode:
        detail = result.stderr.strip() or f'PowerShell exited with status {result.returncode}'
        raise RuntimeError(f'Windows text-to-speech failed: {detail}')
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)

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
    p.add_argument('--no-stream',action='store_true'); p.add_argument('--speak',action='store_true',help='Speak the generated text with the Microsoft Pavel Russian Windows voice'); a=p.parse_args()
    tok=load_tokenizer(); device='cuda' if torch.cuda.is_available() else 'cpu'
    model=SimpleDecoderLM(tok.get_vocab_size()).to(device)
    model.load_state_dict(torch.load(BASE/'model_weights.pt',map_location='cpu',weights_only=True)); model.eval()
    result=generate_text(model,tok,a.prompt,a.tokens,a.temperature,a.top_k,a.top_p,a.repetition_penalty,not a.no_stream)
    if a.no_stream: print(result)
    else: print()
    if a.speak: speak_windows(result)

if __name__=='__main__': main()
