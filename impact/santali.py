# Run this locally, pointed at your Santali CSV.
import pandas as pd, sys
try:
    from indic_transliteration import sanscript
    from indic_transliteration.sanscript import transliterate
    HAVE_T = True
except Exception:
    HAVE_T = False

df = pd.read_csv(sys.argv[1])            # e.g. cis/indic_conformer/santali.csv
ref, hyp = sys.argv[2], sys.argv[3]      # column names: reference prediction

def wer(a,b):
    a,b=a.split(),b.split()
    import numpy as np
    n,m=len(a),len(b)
    dp=list(range(m+1))
    for i in range(1,n+1):
        p=dp[0]; dp[0]=i
        for j in range(1,m+1):
            c=dp[j]; dp[j]=min(dp[j]+1,dp[j-1]+1,p+(a[i-1]!=b[j-1])); p=c
    return dp[m]/max(n,1)

rows=[]
for _,r in df.iterrows():
    R,H=str(r[ref]),str(r[hyp])
    rows.append((wer(R,H),R,H))
rows.sort(reverse=True)
print("=== 10 highest-WER Santali pairs: what LaBSE actually sees ===\n")
for w,R,H in rows[:10]:
    print(f"WER={w:.2f}")
    print(f"  REF native : {R}")
    print(f"  HYP native : {H}")
    if HAVE_T:
        Rt=transliterate(R,sanscript.OL_CHIKI,sanscript.DEVANAGARI)
        Ht=transliterate(H,sanscript.OL_CHIKI,sanscript.DEVANAGARI)
        print(f"  REF ->Deva : {Rt}")
        print(f"  HYP ->Deva : {Ht}")
        if Rt==Ht and R!=H:
            print("  !!! transliteration COLLAPSED distinct texts to identical -> distance will be ~0 (BUG)")
    print()