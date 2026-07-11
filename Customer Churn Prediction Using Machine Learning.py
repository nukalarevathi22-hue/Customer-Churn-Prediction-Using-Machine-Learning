#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

import warnings
warnings.filterwarnings("ignore")


# In[2]:


df = pd.read_csv(r"C:\Users\revat\Downloads\archive (23)\WA_Fn-UseC_-Telco-Customer-Churn.csv")


# In[3]:


df


# In[4]:


df.head()


# In[5]:


df.tail()


# In[6]:


df.shape


# In[7]:


df.columns


# In[8]:


df.info()


# In[9]:


df.describe()


# In[10]:


df.describe(include="object")


# In[11]:


df.isnull().sum()


# In[12]:


df.drop("customerID", axis=1, inplace=True)


# In[13]:


df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")


# In[14]:


df.isnull().sum()


# In[15]:


df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)


# In[16]:


df.isnull().sum()


# In[17]:


plt.figure(figsize=(6,4))
sns.countplot(x="Churn", data=df)
plt.title("Customer Churn")
plt.show()


# In[18]:


plt.figure(figsize=(6,4))
sns.countplot(x="gender", hue="Churn", data=df)
plt.show()


# In[24]:


plt.figure(figsize=(7,4))

sns.countplot(
    x="Contract",
    hue="Churn",
    data=df,
    palette="Set2"
)

plt.title("Churn Distribution by Contract Type")
plt.show()


# In[23]:


plt.figure(figsize=(7,4))

sns.countplot(
    x="InternetService",
    hue="Churn",
    data=df,
    palette="Set2"
)

plt.title("Churn Distribution by Internet Service")
plt.show()


# In[22]:


plt.figure(figsize=(10,4))

sns.countplot(
    x="PaymentMethod",
    hue="Churn",
    data=df,
    palette={"Yes": "red", "No": "green"}
)

plt.xticks(rotation=20)
plt.title("Churn Distribution by Payment Method")
plt.show()


# In[25]:


plt.figure(figsize=(10,4))
sns.countplot(x="PaymentMethod", hue="Churn", data=df)
plt.xticks(rotation=20)
plt.show()


# In[26]:


plt.figure(figsize=(10,4))
sns.countplot(x="PaymentMethod", hue="Churn", data=df, palette={"Yes":"red", "No":"blue"})
plt.xticks(rotation=20)
plt.show()


# In[37]:


plt.figure(figsize=(7,4))
sns.histplot(df["MonthlyCharges"], bins=30,color="#91008D")
plt.show()


# In[34]:


plt.figure(figsize=(7,4))
sns.histplot(df["TotalCharges"], bins=30,color="orange")
plt.show()


# In[32]:


plt.figure(figsize=(7,4))
sns.histplot(df["tenure"], bins=30, color="pink")
plt.show()


# In[39]:


plt.figure(figsize=(6,4))
sns.boxplot(x="Churn", y="TotalCharges", data=df,color="#E22F80")
plt.show()


# In[40]:


le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])


# In[41]:


df.head()


# In[42]:


plt.figure(figsize=(15,10))
sns.heatmap(df.corr(), annot=False, cmap="coolwarm")
plt.show()


# In[43]:


X = df.drop("Churn", axis=1)
y = df["Churn"]


# In[44]:


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


# In[45]:


X_train.shape


# In[46]:


X_test.shape


# In[48]:


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[49]:


lr = LogisticRegression()
lr.fit(X_train, y_train)


# In[50]:


y_pred_lr = lr.predict(X_test)


# In[51]:


accuracy_score(y_test, y_pred_lr)


# In[52]:


print(classification_report(y_test, y_pred_lr))


# In[54]:


cm = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm, annot=True, fmt="o")
plt.show()


# In[55]:


rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)


# In[56]:


accuracy_score(y_test, y_pred_rf)


# In[57]:


print(classification_report(y_test, y_pred_rf))


# In[58]:


xgb = XGBClassifier()
xgb.fit(X_train, y_train)
y_pred_xgb = xgb.predict(X_test)


# In[59]:


accuracy_score(y_test, y_pred_xgb)


# In[60]:


results = pd.DataFrame({

    "Model":[
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy":[

        accuracy_score(y_test,y_pred_lr),

        accuracy_score(y_test,y_pred_rf),

        accuracy_score(y_test,y_pred_xgb)

    ]

})

results


# In[62]:


importance = pd.Series(
    rf.feature_importances_,
    index=X.columns
)

importance.sort_values().plot(
    kind="barh",
    figsize=(10,8),
    color="#5E244E"
)

plt.title("Feature Importance")

plt.show()


# In[63]:


import joblib
joblib.dump(rf, "Customer_Churn_Model.pkl")


# In[69]:


prediction = rf.predict(new_customer_scaled)
print(prediction)


# In[65]:


new_customer = X.iloc[[0]]


# In[66]:


new_customer_scaled = scaler.transform(new_customer)


# In[67]:


prediction = rf.predict(new_customer_scaled)

if prediction[0] == 1:
    print("Customer is likely to Churn.")
else:
    print("Customer is likely to Stay.")


# In[68]:


print("Actual Churn:", y.iloc[0])
print("Predicted Churn:", prediction[0])


# In[ ]:




