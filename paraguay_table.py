# Paraguay dataset (Zenodo 4891308, version 3): table of the photographs. Severe and very severe non-proliferative = grade 3; proliferative and advanced proliferative = grade 4. Used by paraguay_prepare.py.
import re, unicodedata
_z = glob.glob(f"{IN}/**/*V03*.zip", recursive=True); _d = "/tmp/paraguay"
if _z and os.path.isfile(_z[0]): zipfile.ZipFile(_z[0]).extractall(_d)
else: _d = sorted({p.split("/Dataset")[0] for p in glob.glob(f"{IN}/**/Dataset*", recursive=True)}, key=len)[0]
_r = []
for _p in glob.glob(f"{_d}/**/*", recursive=True):
    if not _p.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")) or "__MACOSX" in _p or os.path.basename(_p).startswith("."): continue
    _r.append([_p, os.path.basename(os.path.dirname(_p)), os.path.splitext(os.path.basename(_p))[0]])
_t = pd.DataFrame(_r, columns=["path", "folder", "name"]); print(_t.folder.value_counts().sort_index().to_string(), flush=True)
_c = _t.folder.str.extract(r"([1-7])")[0]; assert _c.notna().all(), "a folder has no class number"; _t["class7"] = _c.astype(int); _n = _t.class7.value_counts().to_dict(); print("photographs by class", _n)
assert [_n.get(i, 0) for i in (4, 5, 6, 7)] == [210, 139, 116, 145], "the numbers are not those of the published page"
T = _t[_t.class7 >= 4].copy(); T["y"] = np.where(T.class7 >= 6, 4, 3); T["id"] = T.class7.astype(str) + "_" + T.name; assert T.id.is_unique
