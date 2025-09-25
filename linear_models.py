import numpy as np

class LinearRegression:
    def __init__(self, use_intercept: bool =True):
        self.use_intercept = use_intercept
        self.coeffs = None
        self.intercept = 0

    def fit(self, X : np.array, y: np.array):
        if self.use_intercept:
            X = np.concatenate((np.ones((X.shape[0], 1)),X), axis= 1)
        self.coeffs = np.linalg.inv(X.T @ X) @ X.T @ y 
        if self.use_intercept:
            self.intercept = self.coeffs[0]
            self.coeffs = self.coeffs[1:]
    
    def predict(self, X):
        if self.coeffs is None:
            raise ValueError('Model not calibrated')
        return self.intercept + X @ self.coeffs
    

X = np.random.randn(1000,3)
y = np.random.randn(1000,1)

model = LinearRegression(True)
model.fit(X,y)
#print(model.predict(X))
        
