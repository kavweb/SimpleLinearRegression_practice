import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import linear_model
from sklearn.metrics import r2_score

df = pd.read_csv('Salary_data.csv')

cdf = df[["YearsExperience" , "Salary"]]
msk = np.random.rand(len(df)) < 0.8
train = cdf[msk]
test = cdf[~msk]

train_x = np.asanyarray(train[["YearsExperience"]])
train_y = np.asanyarray(train[["Salary"]])

regr = linear_model.LinearRegression()
regr.fit(train_x , train_y)

# let's to test it
test_x = np.asanyarray(test[['YearsExperience']])
test_y = np.asanyarray(test[['Salary']])
test_y_ = regr.predict(test_x)

print(f'absolute from argument is about {np.mean(np.absolute(test_y_ - test_y))}')
print(f'MSE from argument is about {np.mean(np.absolute(test_y_ - test_y))**2}')
print(f'R2 about {r2_score(test_y , test_y_)}')

plt.scatter(train_x , train_y , color = "red")
plt.plot(train_x , (regr.coef_[0][0] * train_x)+ regr.intercept_[0])
plt.xlabel('YearsExperience')
plt.ylabel('Salary')
plt.show()