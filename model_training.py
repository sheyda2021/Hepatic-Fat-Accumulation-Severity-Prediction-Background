import pandas as pd
import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                               ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
import warnings, os
warnings.filterwarnings('ignore')
np.random.seed(42)

# ══════════════════════════════════════════════════════════════
# ▌ LOAD DATA  — مسیر صحیح پلتفرم
# ══════════════════════════════════════════════════════════════
# از عکس workspace دیدیم: INPUT = dataset/public/
# OUTPUT = working/
train = pd.read_csv('dataset/public/train.csv')
test  = pd.read_csv('dataset/public/test.csv')

print(f"Train: {train.shape}  |  Test: {test.shape}")
print(f"Class dist: {train['HFA_Level'].value_counts().sort_index().to_dict()}")

TARGET = 'HFA_Level'
feature_cols = [c for c in train.columns if c != TARGET]
X_raw      = train[feature_cols].copy()
y          = train[TARGET].values
X_test_raw = test[feature_cols].copy()

# ══════════════════════════════════════════════════════════════
# ▌ FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════
def engineer_features(df):
    df = df.copy()
    eps = 1e-5

    df['liver_stress']     = df['liver_enzyme_alt'] + df['liver_enzyme_ast']
    df['alt_ast_ratio']    = df['liver_enzyme_alt'] / (df['liver_enzyme_ast'] + eps)
    df['alp_alt_ratio']    = df['liver_enzyme_alp'] / (df['liver_enzyme_alt'] + eps)
    df['alt_alp_product']  = df['liver_enzyme_alt'] * df['liver_enzyme_alp']

    df['tg_hdl_ratio']     = df['triglycerides']  / (df['hdl_cholesterol'] + eps)
    df['ldl_hdl_ratio']    = df['ldl_cholesterol'] / (df['hdl_cholesterol'] + eps)
    df['non_hdl']          = df['ldl_cholesterol'] + df['triglycerides'] / 5 - df['hdl_cholesterol']
    df['glucose_bmi']      = df['blood_glucose']   * df['body_mass_index']
    df['fat_bmi']          = df['body_fat_pct']    * df['body_mass_index']
    df['tg_bmi']           = df['triglycerides']   * df['body_mass_index']
    df['bmi_sq']           = df['body_mass_index'] ** 2
    df['bmi_age']          = df['body_mass_index'] * df['patient_age']

    df['visceral_bmi']     = df['internal_fat_area'] / (df['body_mass_index'] + eps)
    df['vis_rate_area']    = df['internal_fat_rating'] * df['internal_fat_area']
    df['obesity_visceral'] = df['obesity_pct'] * df['internal_fat_rating']
    df['vis_bmi_tg']       = df['internal_fat_area'] * df['body_mass_index'] * df['triglycerides'] / 1e4

    df['water_ratio']      = df['extracellular_water'] / (df['total_water_content'] + eps)
    df['muscle_fat_ratio'] = df['muscle_mass_kg'] / (df['total_fat_kg'] + eps)
    df['fat_kg_pct']       = df['total_fat_kg'] * df['body_fat_pct']

    df['metabolic_score']  = (df['body_mass_index'] * df['triglycerides'] * df['blood_glucose']) / 10000
    df['liver_alt_tg']     = df['liver_enzyme_alt'] * df['triglycerides']
    df['inflammation_alt'] = df['inflammation_marker'] * df['liver_enzyme_alt']
    df['alt_glc']          = df['liver_enzyme_alt'] * df['blood_glucose']

    for col, nm in [
        ('liver_enzyme_alt',  'alt_log'),
        ('liver_enzyme_ast',  'ast_log'),
        ('triglycerides',     'tg_log'),
        ('blood_glucose',     'glc_log'),
        ('internal_fat_area', 'via_log'),
        ('liver_enzyme_alp',  'alp_log'),
    ]:
        df[nm] = np.log1p(df[col])

    df['liver_risk'] = (
        np.log1p(df['liver_enzyme_alt']) * 0.4 +
        np.log1p(df['liver_enzyme_ast']) * 0.3 +
        np.log1p(df['triglycerides'])    * 0.2 +
        np.log1p(df['inflammation_marker'].clip(lower=0)) * 0.1
    )
    return df

X_eng      = engineer_features(X_raw)
X_test_eng = engineer_features(X_test_raw)
X_test_eng = X_test_eng[X_eng.columns]

med = X_eng.median()
X_eng      = X_eng.fillna(med)
X_test_eng = X_test_eng.fillna(med)

X      = X_eng.values
X_test = X_test_eng.values
print(f"Total features: {X.shape[1]}")

# ══════════════════════════════════════════════════════════════
# ▌ SMOTE
# ══════════════════════════════════════════════════════════════
def smote_oversample(X, y):
    classes, counts = np.unique(y, return_counts=True)
    max_n = counts.max()
    Xs, ys = [X], [y]
    for cls, cnt in zip(classes, counts):
        need = max_n - cnt
        if need <= 0:
            continue
        Xc = X[y == cls]
        k  = min(5, len(Xc) - 1)
        if k < 1:
            Xs.append(Xc[np.random.randint(len(Xc), size=need)])
            ys.append(np.full(need, cls))
            continue
        nn = NearestNeighbors(n_neighbors=k + 1).fit(Xc)
        _, nbrs = nn.kneighbors(Xc)
        syns = []
        for _ in range(need):
            i = np.random.randint(len(Xc))
            j = nbrs[i, np.random.randint(1, k + 1)]
            syns.append(Xc[i] + np.random.random() * (Xc[j] - Xc[i]))
        Xs.append(np.array(syns))
        ys.append(np.full(need, cls))
    return np.vstack(Xs), np.concatenate(ys)

X_res, y_res = smote_oversample(X, y)
print(f"After SMOTE: {pd.Series(y_res).value_counts().sort_index().to_dict()}")

scaler    = StandardScaler()
X_res_sc  = scaler.fit_transform(X_res)
X_sc      = scaler.transform(X)
X_test_sc = scaler.transform(X_test)

# ══════════════════════════════════════════════════════════════
# ▌ MODELS
# ══════════════════════════════════════════════════════════════
models = {
    'gb1': GradientBoostingClassifier(n_estimators=600, max_depth=4, learning_rate=0.05,
                                       subsample=0.8, min_samples_leaf=3, max_features=0.8, random_state=42),
    'gb2': GradientBoostingClassifier(n_estimators=400, max_depth=3, learning_rate=0.08,
                                       subsample=0.75, min_samples_leaf=2, max_features=0.7, random_state=123),
    'gb3': GradientBoostingClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                       subsample=0.85, min_samples_leaf=4, max_features=0.85, random_state=7),
    'rf1': RandomForestClassifier(n_estimators=600, min_samples_leaf=2,
                                   class_weight='balanced', random_state=42, n_jobs=-1),
    'rf2': RandomForestClassifier(n_estimators=400, max_depth=12, min_samples_leaf=1,
                                   class_weight='balanced_subsample', random_state=17, n_jobs=-1),
    'et1': ExtraTreesClassifier(n_estimators=600, min_samples_leaf=2,
                                 class_weight='balanced', random_state=42, n_jobs=-1),
    'et2': ExtraTreesClassifier(n_estimators=400, max_depth=15, min_samples_leaf=1,
                                 class_weight='balanced', random_state=99, n_jobs=-1),
    'lr':  LogisticRegression(C=0.3, class_weight='balanced', max_iter=3000,
                               random_state=42, solver='saga'),
    'svm': SVC(C=15, kernel='rbf', gamma='scale', probability=True,
               class_weight='balanced', random_state=42),
}
scaled_models = {'lr', 'svm'}

# ══════════════════════════════════════════════════════════════
# ▌ CROSS VALIDATION
# ══════════════════════════════════════════════════════════════
print("\n─── 5-Fold CV ───")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = {}
for name, model in models.items():
    data = X_res_sc if name in scaled_models else X_res
    sc = cross_val_score(model, data, y_res, cv=skf, scoring='f1_macro', n_jobs=-1)
    cv_scores[name] = sc.mean()
    print(f"  {name:5s}: {sc.mean():.4f} ± {sc.std():.4f}")

weights = np.array([max(cv_scores[n], 0.3) for n in models])
weights /= weights.sum()

# ══════════════════════════════════════════════════════════════
# ▌ TRAIN + PREDICT
# ══════════════════════════════════════════════════════════════
print("\n─── Training Final Models ───")
trained = {}
for name, model in models.items():
    data = X_res_sc if name in scaled_models else X_res
    model.fit(data, y_res)
    trained[name] = model
    print(f"  {name} ✓")

def get_probs(Xu, Xs):
    P = np.zeros((len(Xu), 3))
    for (nm, mdl), w in zip(trained.items(), weights):
        d = Xs if nm in scaled_models else Xu
        P += w * mdl.predict_proba(d)
    return P

train_probs = get_probs(X,      X_sc)
test_probs  = get_probs(X_test, X_test_sc)

# ══════════════════════════════════════════════════════════════
# ▌ THRESHOLD OPTIMIZATION
# ══════════════════════════════════════════════════════════════
def predict_thresh(probs, t2, t1):
    preds = np.zeros(len(probs), dtype=int)
    for i, p in enumerate(probs):
        if p[2] >= t2:
            preds[i] = 2
        elif p[1] >= t1:
            preds[i] = 1
    return preds

best_f1, best_t2, best_t1 = 0, 0.20, 0.35
for t2 in np.arange(0.04, 0.50, 0.02):
    for t1 in np.arange(0.15, 0.75, 0.02):
        prd = predict_thresh(train_probs, t2, t1)
        f1  = f1_score(y, prd, average='macro', zero_division=0)
        if f1 > best_f1:
            best_f1, best_t2, best_t1 = f1, t2, t1

print(f"\n✔ Best thresholds: t2={best_t2:.3f}, t1={best_t1:.3f}")
print(f"✔ Train Macro F1 = {best_f1:.4f}")

final_preds = predict_thresh(test_probs, best_t2, best_t1)
if (final_preds == 2).sum() == 0:
    final_preds[np.argsort(test_probs[:, 2])[-4:]] = 2

print(f"\nFinal distribution:\n{pd.Series(final_preds).value_counts().sort_index()}")

# ══════════════════════════════════════════════════════════════
# ▌ SAVE — خروجی باید در working/ ذخیره بشه
# ══════════════════════════════════════════════════════════════
os.makedirs('working', exist_ok=True)
submission = pd.DataFrame({'id': range(len(final_preds)), 'HFA_Level': final_preds.astype(int)})
submission.to_csv('working/submission.csv', index=False)
print("\n✅ working/submission.csv saved!")
print(submission['HFA_Level'].value_counts().sort_index())
