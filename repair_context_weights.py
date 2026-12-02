"""Restore the two exact weights previously uploaded after successful training.
Run from ChessPredictor. Existing mismatched files are backed up, never deleted.
Does not train models or disable hash verification.
"""
from pathlib import Path
import hashlib, base64, zlib, json, os
from datetime import datetime, timezone

ORIGINALS = [('data/models/clock_context_v2/weights.json', '48a92ea703c13596a1d93f9c3654860dfb0c2825ac1323c8784e22df0cc6ccb2', 'eNrtm9tu28YWhu8L9B2CXKfunA99lY1CoCnKFqpYhqUkLYq++/6WE9szNEkN1du2gCOTa2bW8V9rflh///zThw8f++PDbn/38bcPf8uvPPiqN9+G/d39+bQ53XfGB959vDVd0DnazmxVGHYpOTXELtxa3fd5Z3XQ3U65oK3bRRNuczI2ZGc6P+idyW74+OnH7qf+af94LnbWcRe2Zsi3ynY766PqXN51Sg9dv4s7m7fJ3EYfPDv6pK3fuWzd1u9MsANL7evO98PhcXgqdnZ62OZkc++t0rsu7NKwNWEX0u3gbe54GaJzfjso5Z3yOZuwTb0K29x5E4173bnv+vvhbeMfjpIj96fz8Wnfd4dnS4bcYavdarNTnXZut9W7FJXpVL9Lduh916P41nlrt7HTt0NS3ux8yrf4aFAv57Hx09APD2fZ1Oqkbztl49ZplW517LchGa+cux1CH/WAx9LO+H7X9b0ZHN5LOt3eKmXS0G23H7/v+c+LLQfDrupG2ZcHu6E7f3kaTjz+3+v5x28Pm0cenniz+XNzON5ttqe+UHAkcNptzsdHfUnALwrcdY+b/W5zwKnDdl6y7x5F4QWB+6H/o3z9+Hh8wJ0XLJqQmjBrVspflpo1cEJ8wsopqZGpT8OhO++/Dpv+cOz/2GyH3b7fnyftnRV9b/QFUd8oOmf+7Jr3PpgXHceclPg6PP2F4d9mE7gQmE7gdwJ+UWApgQvJ6QQuBSaM+W7w5/3ptH+4m7VoLDVt1rSUvyy1ZOBYfNrKd1Jztdpg75zoQtU2WL4gerF+G3wwKzpyBI+33dPxK68ugvG87HtXXJL1rbJzzphf9N4bC7Ijd2zpZYf9w7C5/bK9Gy5A+YLwe4dcFPbNwnMuWVj13idLwu1Oeey+PbRqcDofJlN0lc9bVi0U5qooNK66WK6r4tK0ag7N2iPVptwoZPvPn4ftvjsPm92hu1sO1Lzs+/BckvWtsnOhmF/0PgALsiO3z0uOnL10/MjFBx5s7Obz8etw4v1rdBZ93bDovdObF/nVi+bC0LD6fTxaFo0C07BkFKEmzUah2u0fusPmdO7uXubExSAtir8PT4O4XyE+F5LFde+DsSw+CsOi8CgAF/QYA9FD/zR8Fvj6s8X1i+ITcHRZ3K8QnwWlpXUTuLQoPoamJeExOi3rMXL9a2mwz/Gw7//asPLp+PjX8og0Ib0wI81K+3bpi1PSxLKFMWlKem5OmpCdG5QmlZh3+bnrz8IDbY6P5/3x4XTJ6RPyi26flfdr5BtcP7Fw0flT8vPun5CeD8CkKmOsl77dlPFzkhMIvyjp2yRncX1myQSkz0mO0XxGbgzkswePXFpcytqmnAsLFu+gbdPN5QUNt9G2qebSgvlresM0c1Gb51B8F//9haD91veb/ijxOmyeht3wNDz0w+b4cPirpGxfP3z44NSnt1+iUeWv6uXj758mVj58ORwKYZ2qtfZt8YSKT18OjGin45enfhDi+v58fjz99uuv345Ph21/331+lBq+3z/e7Pbb4aY/fv71abj7Inwez5+N/k5STzDSF/joC2z0BS66lYm+wEMvstAtHHQLA93CP69in1u458vMczPv3Mw6N3PO6xnnZr65kW2+wDVfYJov8MytLPMFjnmRYW7hl1vY5RZueRWz3MIrX2aVmznlZka5mU9ezyY3c8mNTHI7j9zOIrdzyFcwyO38cSt7vII7XsEcr+CNr2GNV3DGzYxxK1/czhZfwxVfwxRfwxP/K5b4Go54PUO8mh++gh1u54bbmeF2XvgKVridE25lhBv54GY2+Aou+Aom+Aoe+N+wwFdwwKsZ4LX873r2dxX3u4r5XcX7Xsf6ruJ8VzC+7XzvGrZ3Fde7iuldxfNex/Ku4nhXMLzt/O4adncNt7uG2V3D617F6q7hdNsZ3WY+dwWbu47LXcfkruNxr2Rx13G4axjcFfztKva2lbttZW5bedvVrG0rZ9vG2DbxtY1s7UqudiVTu5KnvZalXcnRrmJo1/CzK9jZ78Tnx/P9cO7eWMpf1I3SUWvnjMlWG52Tdj82l1dO62BjcFn+SFgr//bKG+OctkbHlKMy+dPbhjZqtspBm+i0d7FYpY2Pxjulcw7R81uxTFvnrAk+sWEONqTynVbZ2miV08FZm8otYwwhZqtS8l4pU6gfTEheZ94ETlSm2DAY5aJJNqqcdbK2PCta1EvBumB8UrnUQ+VobHAmBOeUtVmX75y3xmtvrbE64MrKJclYzI7GsK+tlkWdYtIqRJV0wtNv+jvrVTIBd7iYdUihMI3TXEoqBO0Q8MUrpWyy7GYzRyajUyreaZdZR2R47rx2tZMtj6IjQOipXaGJIgucNjjSE/EYS1cqNgwh2xSz/I19LI8jMxz/4euMvqZcRoY4cRk5xFp2KE/DHaifSEuvOa9Y5oPKRNPJX+6ztFLEhBgIJifhalPFDVG8kvk3+ui9rfQn24gseZeTz/4lOOaGjOI8asCTcc4Ov5QFoJ49QeUQcpWiCcWWBhehXxQbcE25KinJWHYNWlwWKyVDMikG8t/7kJKtjFPy9YRIwZFHKZnCy1V+UseknpcM8FaVSmkSPUcWR0cwYlEnRCZREJ5U4fSqlrH9uVqThNDaMs8o8hzYjENxk6tyOlDm1J1Gj2jqABJa+WqE6EHYqfS3HdHdm5TFNVmqMBav2ElFB+poTvWlZ4zShI28jYZqDt6ViqA3C7KXiiRgpZLaR4tR6IkN2VYBpLa9fI2BOjeanKr2lNKxeMaAH5ojqpeZmEfAC+1D0q8HCgZ4tHOgacDCFHLxhlq11GJIfNS5VAQgtRIYUAWcMLYCzGyf4+MoiOhc5WODuTqAzcHnGKo0sD75gBKSILm2GnijSpRYnbWiUuoSEqSMASDNJEttNVAUJSvVMyRV66g40CGCpOQ3We2rl3Qf0s9RZRRh1CWMgVIYJlniQUFTbZqpKkeAgEgLjNm6UgKJRClkibmg/MtbTUkDD4Cpo0IpzURNV9BpMBt/O9xG3jhbJ5MG+9EZ/GB/VxmCk4MB4aKgdc7VOx2lcMEIKoj0rt/haoqVAIO4xKpCLcoksam0vgQmlsgqUI3bUNh7UMibaTzgwBCjNAiSll5dZwLlDnbhfJslY8s+ASC4QCOX1oTTqjTxYKk3gsQgCh2mhDeqXQvo6WewqSwlnEbaETAddd06pTFSNeQQuBm9njQGezOWEM/skKt7l6FjBHGU9mxvC3cgjQWZQiZhTD1ygN3SfHgnsJPrYghBipLg0R9srj1Hu7aGeDkwnn+qMYBRhEwXTCQrXr3qb4AZKzjG/wSs6CY/yoQN6YWkH20hl3OM5kC6AqmHwhRSLAcq6ZJOSotM96lKH2IXI2UMTlCxoSogsJKelugUYDV7V+gtQKyAcLzp8muz1zc4H5cAK0RX6npsg5JhkDSTbs8RdXcWcCHZcBClEmKdbfQkgbpMKCiv6hUQDkCA1tKnqvAB/UpcGp6/ukcHs6PzmCYzvQuo1mk0D2SZTGSaIVB2hFjKgVKW6dF7wDzE10PdDYkfJZPwA4577wBACY3IVI0jsKfSNkVeeio3ADH1XMmIQe3H5wGKeq7NFNhhnGb6NYJ8OlXDHk5J2GMoVoacMMopalvRSo3DTl1BHfMF6MMM7+VnLkCSR8yhMnxaKYxYgOSPDJe5nh/SB5Ur1WE0FkDKmVGBedAWHTzIzCo443GAV5XHgQ06XGbwM9SGtnWLcKS49CS2pgyqTGW3FLhiIBGzcnX8yTIZHAzudiRYFQuXBMjJJ2CUDVxxR+puT8fDl/MLnfjyhyxTVyfOf4Ykek0WKCkKkwZhnsfh53tLLGrWI09WCRDkUUtnypbvdSZSVhCxrHOCi5qcI+NC1bZxGHGggJISQKoyknsTMAU+kFkE2paokklvnIfbpEUXUQwyPjpBUrp5rnognRXIY75mTgtvl63v96YoFwq5eFDdtYYkiXRxhkgakQ5VdnPrc9ITLD8AguralMS/PKb5yT2nAjdxIr4iCFEwoLg2USbS99xz/IMtb01BAJFbn8yRTteXJmqals/Fg9WhgicnLRYnPnuX5dWATBNl9swpSqYlU91+GPToTASHQjTR17emQBXIpIx5FHB5/SGUchHHbdIpq8spA5OTQYP5RO7SuVyGsTKMy10dkM7VrUlupozitHyyoAZRmcYd3U5m9RGGUo4kl5fZ1Uua1Pe+zL40iCy3I/UaVO5N9EzqiklRlMxufHHSHjCQr2YHpiLqpro5YXmWUSF6AdLSm8zoMl3JUM6mpr45eS7/dEYvnnm7Dr/cnAgpLQ0PCPrMXZ2wEmXwnhaTqiDL1ZHyjkrG7eTLYsaGqLmR0tMcWldpzyzEU7loG2ZbU96diL+VLKWh21FX45pHpCgndKUnhHfq/vfpv0//fXr99Ny6f/7pn/8DHHLqsA=='), ('data/models/outcome_v1/weights.json', '586d1bb6033df8fed3a33a376bcf2be35b9b24db57c4747e56dbb32e6de6b589', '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')]

def digest(b):
    return hashlib.sha256(b).hexdigest()


def main():
    root=Path.cwd()
    if not (root/'live_spectator_unified.py').is_file():
        raise SystemExit('Run from your ChessPredictor project directory.')
    plans=[]
    for rel,expected,encoded in ORIGINALS:
        p=root/rel
        original=zlib.decompress(base64.b64decode(encoded))
        if digest(original)!=expected:
            raise RuntimeError('Embedded reference corrupted: '+rel)
        if not p.parent.is_dir():
            raise SystemExit('Missing model directory: '+str(p.parent))
        current=p.read_bytes() if p.is_file() else None
        print(rel)
        print('  expected:',expected)
        print('  actual:  ',digest(current) if current is not None else 'missing')
        if current==original:
            print('  OK - unchanged')
            continue
        try:
            same=current is not None and json.loads(current)==json.loads(original)
        except (ValueError,UnicodeError):
            same=False
        print('  JSON content identical; byte formatting differs' if same else '  Missing or different JSON; restoring uploaded trained version')
        plans.append((p,current,original,expected))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    for p,current,original,expected in plans:
        if current is not None:
            backup=p.with_name(p.name+'.backup_'+stamp)
            with backup.open('xb') as f:f.write(current)
            print('  Backup:',backup)
        tmp=p.with_name(p.name+'.restore_'+stamp)
        with tmp.open('xb') as f:f.write(original)
        os.replace(tmp,p)
        if digest(p.read_bytes())!=expected:
            raise RuntimeError('Restore verification failed: '+str(p))
        print('  Restored and verified:',p)
    for rel,expected,_ in ORIGINALS:
        if digest((root/rel).read_bytes())!=expected:
            raise RuntimeError('Final verification failed: '+rel)
    print('Both context weight hashes verified. No retraining required.')

if __name__=='__main__':
    main()
