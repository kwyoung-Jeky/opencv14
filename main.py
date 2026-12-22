import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

father_height = [165,168,170,172,175,178,180]
child_height = [170,172,174,176,178,181,183]

X = np.array(father_height).reshape(-1,1)
y = np.array(child_height)

model = LinearRegression()
model.fit(X,y)

pred = model.predict([[174]])
print("아빠 키가 174일때 자녀의 키 예측결과: " ,pred)
X_line = np.linspace(min(father_height), max(father_height), 100).reshape(-1,1)
y_line = model.predict(X_line)

plt.scatter(father_height, child_height, label="Data")
plt.plot(X_line, y_line, label="Linear Regreesion")

plt.xlabel("Father's Height (cm)")
plt.ylabel("Child's Height (cm)")
plt.title("Simple Linear Regreession Example")
plt.legend()

plt.show()