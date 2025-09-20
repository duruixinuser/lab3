import numpy as np

def linear_regression(X, y):
    '''
    LINEAR_REGRESSION Linear Regression.
 
    INPUT:  X: training sample features, P-by-N matrix.
            y: training sample labels, 1-by-N row vector.

    OUTPUT: w: learned perceptron parameters, (P+1)-by-1 column vector.
    '''
    P, N = X.shape
    w = np.zeros((P + 1, 1))
    # YOUR CODE HERE
    # begin answer
    #TODO
    X_bias = np.vstack([np.ones(N), X]) #shape (P+1,N)
    y = y.reshape(-1, 1)
    I = np.eye(P + 1)
    I[0, 0] = 0  # 不惩罚偏置项

    w = np.linalg.inv(X_bias @ X_bias.T + 0.1 * I) @ X_bias @ y
    # begin answer
    # end answer
    return w
