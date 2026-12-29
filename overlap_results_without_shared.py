# Paper 2, Experiment 18, third step (study plan, version 18b): results of Experiment 12 again, without the 35 IDRiD photographs that show an eye of RETA. Description only.
import glob, pandas as pd
p = pd.read_csv(glob.glob("/kaggle/input/**/e18_pairs.csv", recursive=True)[0], dtype={"key": str}); p = p[(p.ours == "IDRiD") & (p.train_set == "RETA (IDRiD)")]; NEW = sorted(p[p.details >= 25].key.unique()); assert len(NEW) == 35, len(NEW)
src = open("e12.py").read(); a = "BAD = list(ID[best > CUT]);"; assert src.count(a) == 1; src = src.replace(a, "OLD = list(ID[best > CUT]); BAD = NEW; print('old 28 not in the 35:', sorted(set(OLD) - set(NEW)), '| new:', sorted(set(NEW) - set(OLD)), '| counts', len(OLD), len(NEW));")
exec(src)
