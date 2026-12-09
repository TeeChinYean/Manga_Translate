"""Speed / accuracy bench for ONNX MangaOCR (not a unit test; needs a Noto CJK font and the models).
Run from pdf_translate/:  uv run python ../test/bench_manga_ocr.py
fp32 vs *_int8.onnx (MANGA_OCR_INT8) and beam 4 vs greedy (MANGA_OCR_BEAMS)."""
import os
import time, sys, random, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
sys.path.insert(0, ".")
from core.manga_ocr_onnx import MangaOcrOnnx, post_process
random.seed(1)
fonts=[]
import glob
for path in glob.glob("/usr/share/fonts/opentype/noto/Noto*CJK*.ttc"):
    for i in range(10):
        try: f=ImageFont.truetype(path, 30, index=i)
        except Exception: break
        if "JP" in f.getname()[0]: fonts.append(path+"#"+str(i)); break
texts=["言っておくがその娘が襲いかかってきたんだゾ","え…？","ヒューロン語…！","子供相手に…","ラコタ語…","混血の子供？","なんかあいつ！？","今度は約束だ！？","ひどいじゃないですか…ッ!!","魔法の図書館へようこそ",
"本当に大丈夫なの？","ちょっと待ってください","この街には古い言い伝えがある","おれは絶対にあきらめない","それで、どうするつもりだ","ありがとう！","まさか…","静かにしろ！","司書になりたいんです","今日から君は見習いだ",
"何をしているんですか","知らない文字だ","行くぞ！","うるさいな…","ここが中央図書館か"]
def render(t, fi, vertical):
    path, idx = fi.rsplit("#",1); font=ImageFont.truetype(path, random.choice([26,30,36]), index=int(idx))
    if vertical:
        im=Image.new("RGB",(70,42*len(t)+24),"white"); d=ImageDraw.Draw(im)
        for k,ch in enumerate(t): d.text((16,12+42*k),ch,font=font,fill="black")
    else:
        im=Image.new("RGB",(int(font.getlength(t))+30,70),"white"); ImageDraw.Draw(im).text((15,15),t,font=font,fill="black")
    if random.random()<0.5: im=im.filter(ImageFilter.GaussianBlur(0.8))
    return im
crops=[]; gts=[]
for t in texts:
    for fi in fonts[:2]:
        crops.append(render(t, fi, random.random()<0.7)); gts.append(post_process(t))
def run(d, beams, int8):
    os.environ["MANGA_OCR_INT8"] = "1" if int8 else "0"
    m=MangaOcrOnnx(model_dir=d); m.num_beams=beams
    m.batch(crops[:2])  # warm
    t=time.time(); out=[]
    for i in range(0,len(crops),8): out+=m.batch(crops[i:i+8])
    return out, time.time()-t
M="data/models/manga-ocr-onnx"; Q=M
res={}
for name,d,b,q in [("fp32 beam4",M,4,0),("fp32 greedy",M,1,0),("int8 beam4",Q,4,1),("int8 greedy",Q,1,1)]:
    out,dt=run(d,b,q); res[name]=out
    acc=sum(o==g for o,g in zip(out,gts))/len(gts)
    ref=sum(o==r for o,r in zip(out,res["fp32 beam4"]))/len(gts)
    import difflib
    cer=1-np.mean([difflib.SequenceMatcher(None,o,g).ratio() for o,g in zip(out,gts)])
    print(f"{name:12s} {dt:6.1f}s for {len(crops)} crops | exact {acc:.0%} | same as fp32-beam4 {ref:.0%} | char err ~{cer:.1%}", flush=True)
