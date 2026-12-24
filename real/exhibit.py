"""Build a self-contained replay of held-out predictions, RGB-D matches and memory."""
from pathlib import Path
import base64,csv,gzip,json,collections
from score_blind import ROOT, OUT, load, eval_arrays

def main():
    r=load(OUT/"scored.json")
    raw=load(ROOT/"patches"/"scenes.json")
    frames=load(ROOT/"patches"/"matches.json")
    y=eval_arrays()["P"]
    for row in frames:row.pop()
    with gzip.open(OUT/"predictions.csv.gz","rt") as f:
        sample=collections.defaultdict(dict)
        for t,s,k,m,i,j in list(csv.reader(f))[1:]:
            if t=="P" and k=="11":sample[s].setdefault(m,{})[i]=int(j)
    site=(ROOT/"lab.html").read_text(encoding="utf-8")
    data=dict(images=[x["thumbnails"] for x in raw.values()],m=frames,err=(y*100).round(4).tolist(),
              view=sample,overall=r)
    old=ROOT/"results"/"study"/"trace.html"
    embedded=base64.b64encode(old.read_bytes()).decode() if old.exists() else ""
    site=site.replace("DATA_OBJECT",json.dumps(data,separators=(",",":"))).replace("EARLIER_HTML",embedded)
    (OUT/"lab.html").write_text(site,encoding="utf-8")
    print("Open real/results/blind/lab.html")
if __name__=="__main__":main()
