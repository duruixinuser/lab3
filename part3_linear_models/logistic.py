import numpy as np

def logistic(X, y):
    '''
    LR Logistic Regression.

    INPUT:  X: training sample features, P-by-N matrix.
            y: training sample labels, 1-by-N row vector.

    OUTPUT: w: learned parameters, (P+1)-by-1 column vector.
    '''
    P, N = X.shape
    w = np.zeros((P + 1, 1))
    # YOUR CODE HERE
    # begin answer
    #TODO
    X_bias = np.vstack([np.ones(N), X]) #shape (P+1,N)
    y = y.reshape(-1, 1)


    # Compute predicted probabilities
    z = X_bias.T @ w  # (N, P+1) @ (P+1, 1) = (N, 1)
    y_pred = 1 / (1 + np.exp(-z))
    w = np.linalg.inv(X_bias @ X_bias.T) @ X_bias @ y
    # Compute gradient
    gradient = X_bias @ (y_pred - y) / N  # (P+1, N) @ (N, 1) = (P+1, 1)
        
    # Update weights
    w_new = w - 0.1 * gradient
    w = w_new
    
    # end answer
    
    return w
