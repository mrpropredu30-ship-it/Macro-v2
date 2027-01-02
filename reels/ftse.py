import pandas as pd, yfinance as yf
for n,t in {"S&P 500":"^GSPC","Nasdaq":"^IXIC","DAX":"^GDAXI","CAC 40":"^FCHI","FTSE 100":"^FTSE","Nikkei":"^N225"}.items():
    d=yf.download(t,period="10y",interval="1d",progress=False,auto_adjust=False)
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    d=d.dropna(subset=["Open","Close"])
    gap=(d.Open/d.Close.shift()-1).abs()*1e4
    flat=(gap<1).iloc[1:]
    print("RES",n,"total %.0f%%"%(100*flat.mean()),"par an",{y:int(round(100*v)) for y,v in flat.groupby(flat.index.year).mean().items()},"30 derniers %d"%flat.tail(30).sum())
    if n=="FTSE 100":
        x=pd.DataFrame({"open":d.Open,"veille":d.Close.shift(),"pb":(d.Open/d.Close.shift()-1)*1e4}).tail(8)
        for i,r in x.iterrows(): print("RES",i.date(),round(r.open,1),round(r.veille,1),round(r.pb,1))
