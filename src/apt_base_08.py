# =========================
# LightGBM + 로그 타깃 + 5Fold OOF (성능 회복 대안본)
# - CV: 기본 KFold (옵션: Group/Stratified 토글)
# - 카테고리 정렬(align) 강제
# - 고카디널리티: 빈도 인코딩(아파트명/도로명/구), OOF 타깃 인코딩(아파트명만)
# - 라벨 클리핑 제거(옵션으로 아주 약하게만)
# - 폴드 중앙값 앙상블
# =========================
import warnings, gc, pickle, sys, subprocess, re
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold
from sklearn import metrics
from sklearn.neighbors import KDTree

# ---- LightGBM 설치/임포트 (없으면 설치) ----
try:
    import lightgbm as lgb
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", "lightgbm"])
    import lightgbm as lgb

# ============== 설정 ==============
BASE_DIR = Path("/root/projects/apt-eda")
DATA_DIR = BASE_DIR / "data" / "raw"
train_path = DATA_DIR / "train.csv"
test_path  = DATA_DIR / "test.csv"
bus_path   = DATA_DIR / "bus_feature.csv"
sub_path   = DATA_DIR / "subway_feature.csv"
assert train_path.exists() and test_path.exists(), "train/test 경로를 확인하세요."

NFOLDS = 5
SEED = 42

# CV 모드: 'kfold' | 'group' | 'stratified'
CV_MODE = 'kfold'   # 안정 회복을 위해 기본 KFold로

USE_WEAK_WINSOR = False  # True면 0.5%~99.5% 약한 클리핑
APPLY_CALIB = False      # OOF 기반 1차 보정 사용 여부

TEXT_DROP_HINTS = ["소개", "설명", "clob", "전화", "팩스", "비고", "메모", "기타"]

# ============== 유틸 ==============
def drop_long_text_cols(df: pd.DataFrame, max_mean_len: int = 60) -> pd.DataFrame:
    drop_cols = []
    for c in df.columns:
        if df[c].dtype == object:
            s = df[c].astype(str)
            mean_len = s.str.len().dropna().mean() if len(s) else 0
            if mean_len and mean_len > max_mean_len:
                drop_cols.append(c)
            else:
                low = c.lower()
                if any(h in low for h in TEXT_DROP_HINTS):
                    drop_cols.append(c)
    if drop_cols:
        df = df.drop(columns=list(set(drop_cols)), errors="ignore")
    return df

def downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include=["int64","int32","int","float64","float32","float"]).columns:
        if pd.api.types.is_integer_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], downcast="integer")
        else:
            df[c] = pd.to_numeric(df[c], downcast="float")
    return df

def safe_split_sigungu(df: pd.DataFrame):
    if "시군구" in df.columns:
        parts = df["시군구"].astype(str).str.split()
        df["구"] = parts.map(lambda x: x[1] if isinstance(x, list) and len(x) > 1 else np.nan)
        df.drop(columns=["시군구"], inplace=True)
    return df

def add_minimal_features(df: pd.DataFrame):
    if "전용면적(㎡)" in df.columns and "전용면적" not in df.columns:
        df.rename(columns={"전용면적(㎡)":"전용면적"}, inplace=True)
    if "건축년도" in df.columns:
        df["신축여부"] = (df["건축년도"] >= 2009).astype("Int8")
        current_year = pd.Timestamp.today().year
        df["연식"] = (current_year - df["건축년도"]).astype("float32")
    if "층" in df.columns:
        df["고층"] = (df["층"] >= 15).astype("Int8")
    if "전용면적" in df.columns:
        df["log_area"] = np.log1p(df["전용면적"]).astype("float32")
    return df

def finalize_missing(df: pd.DataFrame):
    num_cols = df.select_dtypes(include=[np.number]).columns
    obj_cols = [c for c in df.columns if c not in num_cols]
    for c in obj_cols:
        df[c] = df[c].fillna("NULL")
    med = df[num_cols].median(numeric_only=True)
    df[num_cols] = df[num_cols].fillna(med)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df[num_cols] = df[num_cols].fillna(med)
    return df

# ---- 좌표 유틸(서울 근사 평면 변환) ----
def latlon_to_meters(lat, lon, lat0=37.55):
    R = 6371000.0
    lat_rad = np.radians(lat); lon_rad = np.radians(lon)
    x = lon_rad * R * np.cos(np.radians(lat0))
    y = lat_rad * R
    return x, y

def find_coord_cols(df: pd.DataFrame):
    candidates = [
        ("좌표X","좌표Y"),
        ("경도","위도"),
        ("X좌표","Y좌표"),
        ("lon","lat"),
        ("x","y"),
    ]
    for cx, cy in candidates:
        if cx in df.columns and cy in df.columns:
            return cx, cy
    return None, None

# ---- POI 거리 기반 피처 ----
def add_poi_distance_features(concat: pd.DataFrame,
                              bus_df: pd.DataFrame|None,
                              sub_df: pd.DataFrame|None,
                              bus_radii=(100.0, 200.0, 400.0, 600.0),
                              sub_radii=(400.0, 600.0, 1000.0, 1500.0),
                              knn_list=(4, 7),
                              prefix_bus="bus",
                              prefix_sub="sub"):
    cx, cy = find_coord_cols(concat)
    if not cx or not cy:
        return concat

    rid_col = "_row_id_tmp_"
    if rid_col in concat.columns:
        concat = concat.drop(columns=[rid_col])
    concat[rid_col] = np.arange(len(concat), dtype=np.int64)

    valid_mask = concat[[cx, cy]].notnull().all(axis=1)
    concat_valid = concat.loc[valid_mask, [rid_col, cx, cy]].copy()
    if concat_valid.empty:
        for prefix, radii in [(prefix_bus, bus_radii), (prefix_sub, sub_radii)]:
            concat[f"{prefix}_min_dist_m"] = np.nan
            for r in radii:
                concat[f"{prefix}_cnt_{int(r)}m"] = np.nan
            for k in knn_list:
                concat[f"{prefix}_knn_mean_d{k}"] = np.nan
        return concat

    apt_x, apt_y = latlon_to_meters(concat_valid[cy].values, concat_valid[cx].values)
    apt_xy = np.c_[apt_x, apt_y]
    out = concat[[rid_col]].copy()

    def _process_poi(poi_df, radii, prefix):
        nonlocal out
        cols_to_add = [f"{prefix}_min_dist_m"] + \
                      [f"{prefix}_cnt_{int(r)}m" for r in radii] + \
                      [f"{prefix}_knn_mean_d{k}" for k in knn_list]

        if poi_df is None or poi_df.empty:
            tmp = pd.DataFrame({rid_col: concat_valid[rid_col].values})
            for c in cols_to_add: tmp[c] = np.nan
            out = out.merge(tmp, on=rid_col, how="left", copy=False, sort=False)
            return

        pcx, pcy = find_coord_cols(poi_df)
        if not pcx or not pcy:
            tmp = pd.DataFrame({rid_col: concat_valid[rid_col].values})
            for c in cols_to_add: tmp[c] = np.nan
            out = out.merge(tmp, on=rid_col, how="left", copy=False, sort=False)
            return

        poi_valid = poi_df.dropna(subset=[pcx, pcy]).copy()
        if poi_valid.empty:
            tmp = pd.DataFrame({rid_col: concat_valid[rid_col].values})
            for c in cols_to_add: tmp[c] = np.nan
            out = out.merge(tmp, on=rid_col, how="left", copy=False, sort=False)
            return

        px_m, py_m = latlon_to_meters(poi_valid[pcy].values, poi_valid[pcx].values)
        poi_xy = np.c_[px_m, py_m]
        tree = KDTree(poi_xy)

        # 최소거리
        dist_min, _ = tree.query(apt_xy, k=1)
        dist_min = dist_min.ravel().astype("float32")

        # 반경 내 개수
        cnt_dict = {}
        for r in radii:
            cnt = tree.query_radius(apt_xy, r=r, count_only=True).astype("int32")
            cnt_dict[int(r)] = cnt

        # KNN 평균거리
        knn_means = {}
        k_max = min(max(knn_list), len(poi_xy))
        if k_max >= 1:
            dist_k, _ = tree.query(apt_xy, k=k_max)
            if k_max == 1:
                dist_k = dist_k.reshape(-1, 1)
            for k in knn_list:
                k_eff = min(k, k_max)
                knn_means[k] = dist_k[:, :k_eff].mean(axis=1).astype("float32")
        else:
            for k in knn_list:
                knn_means[k] = np.full(len(apt_xy), np.nan, dtype="float32")

        tmp = pd.DataFrame({rid_col: concat_valid[rid_col].values,
                            f"{prefix}_min_dist_m": dist_min})
        for r in radii:
            tmp[f"{prefix}_cnt_{int(r)}m"] = cnt_dict[int(r)]
        for k in knn_list:
            tmp[f"{prefix}_knn_mean_d{k}"] = knn_means[k]

        out = out.merge(tmp, on=rid_col, how="left", copy=False, sort=False)

    _process_poi(bus_df, bus_radii, prefix_bus)
    _process_poi(sub_df, sub_radii, prefix_sub)

    concat = concat.merge(out, on=rid_col, how="left")
    concat.drop(columns=[rid_col], inplace=True, errors="ignore")
    concat = downcast_numeric(concat)
    return concat

def sanitize_columns(df: pd.DataFrame):
    mapping = {}; seen = set()
    for c in df.columns:
        new = re.sub(r'[^0-9A-Za-z가-힣_]+', '_', str(c))
        new = re.sub(r'_+', '_', new).strip('_')
        if new == '': new = 'col'
        base = new; k = 1
        while new in seen:
            new = f"{base}_{k}"; k += 1
        if new != c: mapping[c] = new
        seen.add(new)
    return df.rename(columns=mapping), mapping

def predict_in_batches_lgb(model, X, batch_size=200_000):
    n = len(X)
    out = np.empty(n, dtype=np.float32)
    start = 0
    while start < n:
        end = min(start + batch_size, n)
        out[start:end] = model.predict(X.iloc[start:end], num_iteration=model.best_iteration_)
        start = end
    return out

# ---- 시간 특성 ----
def add_time_features(df: pd.DataFrame, colmap: dict):
    ym = colmap.get("계약년월","계약년월")
    d  = colmap.get("계약일","계약일")
    if ym in df.columns:
        yymm = pd.to_numeric(df[ym], errors="coerce")
        df["year"]  = (yymm // 100).astype("float32")
        df["month"] = (yymm % 100).astype("float32")
        df["qtr"]   = (((df["month"]-1)//3 + 1)).astype("float32")
        df["month_sin"] = np.sin(2*np.pi*df["month"]/12).astype("float32")
        df["month_cos"] = np.cos(2*np.pi*df["month"]/12).astype("float32")
    if d in df.columns:
        df["day"] = pd.to_numeric(df[d], errors="coerce").astype("float32")
    return df

# ---- 빈도 인코딩(누수 없음) ----
def add_freq_encoding(df, cols):
    for c in cols:
        if c in df.columns:
            vc = df[c].astype(str).value_counts()
            df[f"{c}_freq"] = df[c].astype(str).map(vc).astype("float32")
    return df

# ---- KFold 타깃 평균 인코딩(누수 차단, 아파트명만) ----
def kfold_target_encoding(train_df, test_df, col, target, n_splits=5, seed=42, smooth=50):
    df_tr = train_df[[col, target]].copy()
    oof_te = np.zeros(len(df_tr), dtype=np.float32)
    global_mean = df_tr[target].mean()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_idx, val_idx in kf.split(df_tr):
        m = df_tr.iloc[tr_idx].groupby(col)[target].agg(['mean','count'])
        m['te'] = (m['mean']*m['count'] + global_mean*smooth) / (m['count'] + smooth)
        oof_te[val_idx] = df_tr.iloc[val_idx][col].map(m['te']).fillna(global_mean).values
    m_all = df_tr.groupby(col)[target].agg(['mean','count'])
    m_all['te'] = (m_all['mean']*m_all['count'] + global_mean*smooth) / (m_all['count'] + smooth)
    test_te = test_df[col].map(m_all['te']).fillna(global_mean).astype("float32")
    return oof_te.astype("float32"), test_te

# ---- 카테고리 정렬(align) ----
from pandas.api.types import CategoricalDtype
def align_categories(train_df, test_df, cat_cols):
    for c in cat_cols:
        if c in train_df.columns and c in test_df.columns:
            cat1 = train_df[c].astype('category').cat.categories
            cat2 = test_df[c].astype('category').cat.categories
            union = pd.Index(sorted(set(cat1).union(set(cat2))))
            dtype = CategoricalDtype(union)
            train_df[c] = train_df[c].astype(dtype)
            test_df[c] = test_df[c].astype(dtype)
    return train_df, test_df

# ============== 데이터 로드/기본 처리 ==============
train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)
bus   = pd.read_csv(bus_path) if bus_path.exists() else None
sub   = pd.read_csv(sub_path) if sub_path.exists() else None

train = drop_long_text_cols(train); test = drop_long_text_cols(test)
train = safe_split_sigungu(train);  test = safe_split_sigungu(test)
train = add_minimal_features(train); test = add_minimal_features(test)
train = downcast_numeric(train);     test = downcast_numeric(test)

# 타깃 탐색
CANDIDATE_TARGETS = ["target", "거래금액", "거래금액(만원)", "price", "실거래가"]
orig_target_col = None
for cand in CANDIDATE_TARGETS:
    if cand in train.columns and cand not in test.columns:
        orig_target_col = cand; break
if orig_target_col is None and "target" in train.columns:
    orig_target_col = "target"
assert orig_target_col is not None, "타깃 컬럼을 train에서 찾지 못했습니다."

# 합치기
train["is_test"] = 0; test["is_test"] = 1
concat = pd.concat([train, test], ignore_index=True)

# placeholder 정리
for col in ["등기신청일자","거래유형","중개사소재지"]:
    if col in concat.columns:
        concat[col] = concat[col].replace([" ", "-", "0", "0000-00-00", "미기재", "."], np.nan)

# POI 피처
concat = add_poi_distance_features(
    concat=concat,
    bus_df=bus,
    sub_df=sub,
    bus_radii=(100.0, 200.0, 400.0, 600.0),
    sub_radii=(400.0, 600.0, 1000.0, 1500.0),
    knn_list=(4, 7),
    prefix_bus="bus",
    prefix_sub="sub"
)

# 컬럼명 정화 & 시간 특성
concat, colmap = sanitize_columns(concat)
concat = add_time_features(concat, colmap)

# 빈도 인코딩(고카디널리티 후보)
HC_CATS = [colmap.get(x, x) for x in ["아파트명","도로명","구"] if colmap.get(x, x) in concat.columns]
concat = add_freq_encoding(concat, HC_CATS)

# 결측 보정
concat = finalize_missing(concat)

# 타깃/플래그
target_col = colmap.get(orig_target_col, orig_target_col)
is_test_col = colmap.get("is_test", "is_test")

# 카테고리 캐스팅
num_cols_all = concat.select_dtypes(include=[np.number]).columns.tolist()
obj_cols_all = [c for c in concat.columns if c not in num_cols_all]
for c in obj_cols_all:
    concat[c] = concat[c].astype("category")

# 분할
train2 = concat[concat[is_test_col]==0].drop(columns=[is_test_col]).copy()
test2  = concat[concat[is_test_col]==1].drop(columns=[is_test_col]).copy()

# 타깃/피처
train2 = train2.dropna(subset=[target_col])
y = train2[target_col].astype("float32").values
X = train2.drop(columns=[target_col])

# ---- OOF 타깃 인코딩: 아파트명 1개만 ----
APT_COL = colmap.get("아파트명","아파트명")
if APT_COL in X.columns:
    tr_te, te_te = kfold_target_encoding(
        train_df=train2.assign(_t=y),
        test_df=test2,
        col=APT_COL, target="_t",
        n_splits=NFOLDS, seed=SEED, smooth=80
    )
    te_name = f"{APT_COL}_te"
    X[te_name] = tr_te
    test2[te_name] = te_te

# 남은 결측/카테고리 세팅 + 카테고리 align
X = X.fillna(X.median(numeric_only=True))
categorical_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
for c in categorical_cols:
    if c in test2.columns:
        test2[c] = test2[c].astype("category")
# align categories
X, test2 = align_categories(X, test2, categorical_cols + [APT_COL] if APT_COL in X.columns else categorical_cols)

# ---- (옵션) 약한 윈저라이즈 ----
if USE_WEAK_WINSOR:
    ql, qh = np.percentile(y, [0.5, 99.5])
    y = np.clip(y, ql, qh).astype("float32")

# --------- 로그 타깃 ----------
y_log = np.log1p(y)

# ============== CV 구성 ==============
if CV_MODE == 'group' and APT_COL in X.columns:
    kf_iter = GroupKFold(n_splits=NFOLDS).split(X, y_log, groups=X[APT_COL].astype(str))
    print(f"[CV] GroupKFold by {APT_COL}")
elif CV_MODE == 'stratified':
    y_bins = pd.qcut(np.expm1(y_log), q=min(50, len(y_log)), labels=False, duplicates='drop')
    kf_iter = StratifiedKFold(n_splits=NFOLDS, shuffle=True, random_state=SEED).split(X, y_bins)
    print("[CV] StratifiedKFold on target bins")
else:
    kf_iter = KFold(n_splits=NFOLDS, shuffle=True, random_state=SEED).split(X, y_log)
    print("[CV] KFold (shuffle=True)")

# ============== 학습/예측 ==============
oof_pred_log = np.zeros(len(X), dtype=np.float32)
test_pred_log_folds = np.zeros((len(test2), NFOLDS), dtype=np.float32)
fold_rmses = []

# —— 파라미터: 원안 근접 + 살짝 보수
lgb_params = dict(
    objective="regression",
    boosting_type="gbdt",
    n_estimators=9000,
    learning_rate=0.03,
    num_leaves=128,          # 원안(112)에서 소폭↑
    max_depth=-1,
    min_data_in_leaf=35,
    feature_fraction=0.85,
    bagging_fraction=0.80,
    bagging_freq=1,
    lambda_l1=0.0,
    lambda_l2=5.0,
    random_state=SEED,
    n_jobs=-1
)

callbacks = [
    lgb.early_stopping(stopping_rounds=300, first_metric_only=False, verbose=True),
    lgb.log_evaluation(period=100)
]

# 테스트 특징행렬(고정)
X_test_full = test2.drop(columns=[target_col], errors="ignore")
X_test_full = X_test_full.fillna(X_test_full.median(numeric_only=True))
for c in categorical_cols:
    if c in X_test_full.columns:
        X_test_full[c] = X_test_full[c].astype("category")
# align once more just in case
_, X_test_full = align_categories(X, X_test_full, categorical_cols + [APT_COL] if APT_COL in X.columns else categorical_cols)

models = []
for fold, (tr_idx, val_idx) in enumerate(kf_iter, 1):
    X_tr, X_val = X.iloc[tr_idx].copy(), X.iloc[val_idx].copy()
    y_tr, y_val = y_log[tr_idx], y_log[val_idx]

    for c in categorical_cols:
        X_tr[c] = X_tr[c].astype("category")
        X_val[c] = X_val[c].astype("category")

    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_tr, y_tr), (X_val, y_val)],
        eval_metric="rmse",
        categorical_feature=categorical_cols,
        callbacks=callbacks
    )

    # 검증 예측 (로그스케일)
    val_pred_log = model.predict(X_val, num_iteration=model.best_iteration_)
    oof_pred_log[val_idx] = val_pred_log

    # 원 스케일 RMSE(폴드)
    val_pred = np.expm1(val_pred_log)
    val_true = np.expm1(y_val)
    fold_rmse = np.sqrt(metrics.mean_squared_error(val_true, val_pred))
    fold_rmses.append(fold_rmse)
    print(f"[Fold {fold}] RMSE(original) = {fold_rmse:,.4f} | best_iter={model.best_iteration_}")

    # 테스트 예측(로그)
    test_pred_log_folds[:, fold-1] = predict_in_batches_lgb(model, X_test_full, batch_size=200_000)
    models.append(model)

# ====== OOF 전체 점수 ======
oof_pred = np.expm1(oof_pred_log)
oof_true = y
oof_rmse = np.sqrt(metrics.mean_squared_error(oof_true, oof_pred))
print(f"\n[OOF] RMSE(original) = {oof_rmse:,.4f}")
print(f"[Folds] RMSEs = {[round(r,2) for r in fold_rmses]} | Mean = {np.mean(fold_rmses):,.2f}")

# ====== 테스트 예측(폴드 '중앙값', 로그→원복) ======
test_pred_log = np.median(test_pred_log_folds, axis=1)
test_pred = np.expm1(test_pred_log)

# ====== (옵션) OOF 기반 1차 보정 ======
if APPLY_CALIB:
    from sklearn.linear_model import LinearRegression
    reg = LinearRegression()
    reg.fit(oof_pred.reshape(-1,1), oof_true)
    test_pred = reg.predict(test_pred.reshape(-1,1))
    print("[Post] Applied linear calibration from OOF")

# ====== 제출: 음수 방지 + 정수 변환 ======
test_pred = np.clip(test_pred, 0, None)
pred_int = np.rint(np.nan_to_num(test_pred, nan=0.0)).astype(np.int64)
pd.DataFrame({"target": pred_int}).to_csv("output.csv", index=False)

# (옵션) 첫 폴드 모델 저장
with open("saved_model_fold1.pkl", "wb") as f:
    pickle.dump(models[0], f, protocol=4)

# 정리
del train, test, train2, concat, X, X_tr, X_val, y, y_log, X_test_full
gc.collect()
print("\n[Done] output.csv (대안본: KFold/카테고리정렬/빈도+OOF-TE/중앙값앙상블)")
