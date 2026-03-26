    
import pandas as pd


df = pd.read_csv(
    "sms_spam_collection/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "message"],
)
print(df.head())
print(df.describe())
print(df.info())
print("Missing values:\n", df.isnull().sum())
print("Duplicate entries:", df.duplicated().sum())