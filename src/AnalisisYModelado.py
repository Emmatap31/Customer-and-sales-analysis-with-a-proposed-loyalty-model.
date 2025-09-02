import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import make_scorer, f1_score, classification_report
from sklearn.tree import DecisionTreeClassifier as CART
from sklearn.ensemble import RandomForestClassifier
from scipy.stats import randint, uniform, loguniform
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as LRR
from sklearn.inspection import PartialDependenceDisplay
import matplotlib.pyplot as plt

#Se cargan los datos
df = pd.read_csv('dataset.csv')

#Eliminamos customer_id
df = df.iloc[:,1:]

#Las variables categóricas pasan a ser números
from sklearn.preprocessing import LabelEncoder

df_enc = df.copy()
label_maps = {}

for col in df_enc.select_dtypes(include=['object']).columns:
    le = LabelEncoder()

    df_enc[col] = le.fit_transform(df_enc[col])
    label_maps[col] = dict(zip(le.classes_, le.transform(le.classes_)))


#Observamos que número le toca a cada país o genero
print(label_maps)

#Dividimos en conjuntos de entrenamiento y conjuntos de prueba
#y_train y y_test se convierten en vectores
X = df_enc.drop(columns=["churn"])
y = df[["churn"]].squeeze()
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=100, test_size=0.2, stratify=df[["churn"]])

strkfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1_scorer = make_scorer(f1_score, average = 'binary')

#Arboles de decisión-------------------------------------
#Se va a buscar el número mínimo de muestras por hoja adecuado
#   basándonos en el F1 score

cart = CART(random_state=42)
param_grid = {
    'min_samples_leaf' : [1, 2, 5, 10, 15, 20, 21, 22, 23, 24, 25, 26,50]
}

grids = GridSearchCV(
    estimator=cart,
    param_grid=param_grid,
    cv=strkfold,
    scoring=f1_scorer,
    n_jobs=-1
)
grids.fit(X_train, y_train)

modelcart = grids.best_estimator_
y_pred = modelcart.predict(X_test)

print("Evaluación del modelo de árboles de decisión")
print(classification_report(y_test, y_pred))

#Bosque aleatorio--------------------
forest = RandomForestClassifier(random_state=42)
param_dist = {
    'n_estimators' : randint(100,500),
    'max_depth' : [None] + list(range(5,30)),
    'min_samples_leaf' : randint(1,10),
    'min_samples_split' : randint(2,10),
    'max_features' : [None, 'sqrt', 'log2', 0.5, 0.75]
}

random_search = RandomizedSearchCV(
    estimator=forest, 
    param_distributions=param_dist, 
    cv =strkfold,
    scoring=f1_scorer,
    n_jobs=-1,
    random_state=42,
    n_iter=2
    )

random_search.fit(X_train, y_train)

forest = random_search.best_estimator_
y_pred = forest.predict(X_test)

print("Evaluación del modelo de Random Forest:")
print(classification_report(y_test, y_pred))


#XGBoost-----------------------------
xgboost = XGBClassifier(random_state=42)


param_dist = {
    'n_estimators' : randint(100, 300),
    'learning_rate' : uniform(0,0.8),
    'subsample' : uniform(0,0.8),
    'gamma' : uniform(0,1),
    'min_child_weight': randint(1,5)
}
rd = RandomizedSearchCV(
    estimator=xgboost,
    param_distributions=param_dist,
    cv = strkfold,
    scoring=f1_scorer,
    n_jobs=-1,
    random_state=42,
    n_iter=5
)
rd.fit(X_train, y_train)

xgboost = rd.best_estimator_
y_pred = xgboost.predict(X_test)
print("Evaluación del modelo XGBoost")
print(classification_report(y_test, y_pred))

#Regresión logistica--------------------
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

#Parámetros
lrr = LRR(max_iter=2000)
param_dist = [
    {'penalty':['l2'], 'C':loguniform(0.01, 100)},
    {'penalty' : ['elasticnet'], 'C':loguniform(0.01, 100),
     'l1_ratio':uniform(0,1), 'solver':['saga']}
]

rd = RandomizedSearchCV(
    estimator=lrr,
    param_distributions=param_dist,
    n_iter=10,
    scoring=f1_scorer,
    cv=strkfold,
    random_state=42,
    n_jobs=-1
)

rd.fit(X_train_scaled, y_train)

lrrb = rd.best_estimator_
y_pred = lrrb.predict(X_test_scaled)

print("Evaluación del modelo de regresión logpistica")
print(classification_report(y_test, y_pred))

y_proba = lrrb.predict_proba(X_test_scaled)[:,1]
y_pred = (y_proba >= 0.2).astype(int)
print("Evaluación del modelo de regresión logística si se clasifica como churn a aquel con mas de 0.3 de probabilidad")
print(classification_report(y_test, y_pred))




importances = xgboost.feature_importances_
features = X_train.columns

df_importances = pd.DataFrame({
    "Feature": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)


print("Importancias de las variables de xgboost")
print(df_importances)



PartialDependenceDisplay.from_estimator(xgboost, X, ["age"])
plt.show()
