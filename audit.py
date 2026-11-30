import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")

print("\nSUBSCRIBERS")
print("="*50)
print("Shape:", subs.shape)

print("\nMissing Values:")
print(subs.isna().sum())

print("\nDuplicate Rows:")
print(subs.duplicated().sum())

print("\nDistinct subscriber_id:")
print(subs["subscriber_id"].nunique())

print("\nRaw city spellings:")
print(subs["city"].nunique())

print("\nRaw auto_renew spellings:")
print(subs["auto_renew"].nunique())


print("\nRECHARGES")
print("="*50)
print("Shape:", rech.shape)

print("\nDuplicate Rows:")
print(rech.duplicated().sum())

print("\nDistinct recharge_id:")
print(rech["recharge_id"].nunique())

print("\nStatus spellings:")
print(rech["status"].nunique())