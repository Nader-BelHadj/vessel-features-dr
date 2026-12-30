# FDR26: table of the photographs (path, grade, name, patient). The first eight characters of a name identify the patient. Used by fdr26_prepare.py.
import re
_x = glob.glob(f"{IN}/**/metadata_classification_DR.xlsx", recursive=True)[0]; _t = pd.read_excel(_x, sheet_name="Toutes", dtype={"image_id": str}); assert len(_t) == 3000 and _t.image_id.is_unique
_d = "/tmp/fdr26"; _z = glob.glob(f"{IN}/**/Fundus_FDR26.zip", recursive=True)
if _z and os.path.isfile(_z[0]): zipfile.ZipFile(_z[0]).extractall(_d)
else: _d = os.path.dirname(_x)
_f = {}
for _p in glob.glob(f"{_d}/**/*", recursive=True):
    if _p.lower().endswith((".jpg", ".jpeg", ".png")): _f.setdefault(os.path.splitext(os.path.basename(_p))[0].strip().upper(), []).append(_p)
print("image files", sum(map(len, _f.values())), "| names used twice", sum(len(v) > 1 for v in _f.values()))
_t["path"] = [(_f.get(i.strip().upper()) or ["missing"])[0] for i in _t.image_id]; _c = _t.path.str.extract(r"[/\\](?:DR|Classe|classe|class)?[ _]?([0-4])[^/\\]*[/\\][^/\\]*$")[0]
if _c.notna().any(): print("folders with a class number:", int(_c.notna().sum()), "| folder and table disagree:", int((_c.dropna().astype(int) != _t.classe[_c.notna()]).sum()))
T = pd.DataFrame(dict(path=_t.path, y=_t.classe.astype(int), id=_t.image_id, patient=_t.image_id.str[:8])); print("all grades", T.y.value_counts().sort_index().to_dict(), "| missing files", int((T.path == "missing").sum())); T = T[T.path != "missing"]
