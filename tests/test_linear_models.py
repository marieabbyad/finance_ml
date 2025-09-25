from linear_models import LinearRegression
import numpy as np



def test_intercept():
    X = np.random.randn(100,3)
    y = 1+np.random.randn(100,1)
    model_true = LinearRegression(True)
    model_false = LinearRegression(False)
    model_true.fit(X,y)
    model_false.fit(X,y)

    print(model_false.intercept)
    

    assert model_false.intercept == 0
    assert model_true.intercept != 0





def test_no_intercept():
    X = np.random.randn(1000,5)
    coeffs = np.array([3.,6.,8.,1.,9.])
    y = X @ coeffs
    model = LinearRegression(False)
    model.fit(X,y)

    model.predict(X)

    assert np.any(model.coeffs == coeffs)
    assert np.any(model.predict(X) == y)