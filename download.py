from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request,hashlib,time,json
base=Path(__file__).resolve().parent/'data'
def get(task):
    symbol,month=task
    path=base/f'{symbol}-2025-{month:02d}.zip'
    check=path.with_suffix('.sha256')
    url=f'https://data.binance.vision/data/spot/monthly/klines/{symbol}/5m/{symbol}-5m-2025-{month:02d}.zip'
    for attempt in range(3):
        try:
            if not path.exists(): path.write_bytes(urllib.request.urlopen(url,timeout=35).read())
            if not check.exists(): check.write_bytes(urllib.request.urlopen(url+'.CHECKSUM',timeout=35).read())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==check.read_text().split()[0]
            print(symbol,month,'verified',flush=True)
            return
        except Exception as e:
            if attempt==2: print(symbol,month,type(e).__name__,flush=True)
with ThreadPoolExecutor(max_workers=6) as ex:
    list(ex.map(get,[(s,m) for s in ['BTCUSDT','ETHUSDT'] for m in range(1,7)]))
