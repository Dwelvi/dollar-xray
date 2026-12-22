import time, torch, torchaudio as ta
from chatterbox.tts import ChatterboxTTS
t0=time.time()
m = ChatterboxTTS.from_pretrained(device="cpu")
print("load", round(time.time()-t0,1))
lines=["Why does your Mastercard get declined at Costco?","It's not your card.","Costco takes just one credit card brand. And that's a deal, not an accident."]
for name, ex, cfg in [("G_chatterbox_calm",0.5,0.5),("H_chatterbox_punchy",0.7,0.35)]:
    t=time.time(); parts=[]
    for l in lines:
        w=m.generate(l, exaggeration=ex, cfg_weight=cfg)
        parts += [w, torch.zeros(1,int(m.sr*0.28))]
    a=torch.cat(parts,dim=1); ta.save(f"out/{name}.wav", a, m.sr)
    print(name, "secs audio", round(a.shape[1]/m.sr,1), "took", round(time.time()-t,1))
