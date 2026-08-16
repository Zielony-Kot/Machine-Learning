function [W1, W2] = uczTitanic(W1, W2, P, T, lr, BETA)
  % P: S x batch_size
  % T: 1 x batch_size
  %Ir: współczynnik uczenia
  % BETA: współczynnik stromości

    batch_size = size(P, 2);

    % zmienne do sumowania gradientów
    dW1_sum = zeros(size(W1));
    dW2_sum = zeros(size(W2));

    for k = 1:batch_size
        X = P(:, k);  %S x 1
        Tk = T(k);    %skalar

        % forward
        [A1, A2] = dzialajTitanic(W1, W2, X, BETA); % A1: K1 x 1, A2: K2 x 1

        % delty
        D2 = (A2 - Tk);  %delta wyjścia, K2 x 1 (dla K2=1 to 1x1)
        W2nb = W2(2:end,:);  %błąd warstwy ukrytej, K1 x K2
        D1 = (W2nb * D2) .* (BETA * A1 .* (1-A1));  %K1 x 1

        % gradienty
        X1 = [-1; X];  %(S+1 x 1)
        X2 = [-1; A1];  %(K1+1 x 1)

        dW2_sum = dW2_sum + X2 * D2';    % (K1+1 x K2)
        dW1_sum = dW1_sum + X1 * D1';    % (S+1 x K1)
    end

    % jedna aktualizacja wag na batch
    W1 -= lr * (dW1_sum / batch_size);
    W2 -= lr * (dW2_sum / batch_size);
end


