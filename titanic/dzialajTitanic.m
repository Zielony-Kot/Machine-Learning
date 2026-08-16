function [Y1, Y2] = dzialajTitanic(W1, W2, X, BETA)
    % W1, W2: macierze wag
    % X: wejście (S x 1)
    % BETA: współczynnik stromości

    % warstwa ukryta
    X1 = [ -1; X ]; %(S+1 x 1)
    U1 = W1' * X1;  % (K1 x 1)
    Y1 = 1.0 ./ (1.0 + exp(-BETA * U1));

    % warstwa wyjściowa
    X2 = [ -1; Y1 ];   %(K1+1 x 1)
    U2 = W2' * X2;    %(K2 x 1)
    Y2 = 1.0 ./ (1.0 + exp(-BETA * U2));

end
