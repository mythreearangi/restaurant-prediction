import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset

df = pd.read_csv('tips.csv')

print(df.head())

# Encode categorical columns

le_sex = LabelEncoder()
le_smoker = LabelEncoder()
le_day = LabelEncoder()
le_time = LabelEncoder()

# Transform columns

df['sex'] = le_sex.fit_transform(df['sex'])
df['smoker'] = le_smoker.fit_transform(df['smoker'])
df['day'] = le_day.fit_transform(df['day'])
df['time'] = le_time.fit_transform(df['time'])

# Independent variables

X = df[['total_bill', 'sex', 'smoker', 'day', 'time', 'size']]
y = df['tip']

# Train-test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model

model = LinearRegression()
model.fit(X_train, y_train)

# Predictions

predictions = model.predict(X_test)

# Accuracy

mae = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", mae)

# Save model

pickle.dump(model, open('models/tips_model.pkl', 'wb'))

print("Model saved successfully")