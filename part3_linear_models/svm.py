import numpy as np
from scipy.optimize import minimize
def svm(X, y):
    '''
    SVM Support vector machine.

    INPUT:  X: training sample features, P-by-N matrix.
            y: training sample labels, 1-by-N row vector.

    OUTPUT: w: learned perceptron parameters, (P+1)-by-1 column vector.
            num: number of support vectors

    '''
    P, N = X.shape
    w = np.zeros((P + 1, 1))
    num = 0

    # YOUR CODE HERE
    # Please implement SVM with scipy.optimize. You should be able to implement
    # it within 20 lines of code. The optimization should converge wtih any method
    # that support constrain.
    #TODO
    # begin answer
    X_bias = np.vstack((X, np.ones(N)))
    Y = np.diag(y)
    X_bias_T = X_bias.T

    H = np.dot(Y, X_bias_T.T).dot(np.dot(X_bias_T, Y))
    def objective(alpha):
        return 0.5 * np.dot(alpha.T, np.dot(H, alpha)) - np.sum(alpha)
    constraints = (
        {'type': 'eq', 'fun': lambda alpha: np.dot(alpha, y.reshape(-1))},
    )
    bounds = [(0, None) for _ in range(N)]
    alpha0 = np.zeros(N)
    res = minimize(objective, alpha0, method='SLSQP', bounds=bounds, constraints=constraints)
    alpha = res.x
    sv = alpha > 1e-5
    num = np.sum(sv)
    w = np.dot(X_bias_T[sv].T, (alpha[sv] * y.reshape(-1)[sv]).reshape(-1, 1))
    # end answer
    return w, num

