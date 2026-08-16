function [W1, W2, err_history, Y1_history, Y2_history] = uczXor(W1, W2, X, T, eta, epoki)
  beta = 5;
  err_history = zeros(epoki, 1);
  K1 = size(W1,2);
  K2 = size(W2,2);

  % inicjalizacja historii wyjść
  Y1_history = zeros(K1, size(X,2), epoki);
  Y2_history = zeros(K2, size(X,2), epoki);

  for n = 1:epoki
    total_error = 0;
    for i = 1:size(X, 2)
      % forward propagation
      [Y1, Y2] = dzialajXor(W1, W2, X(:, i));

      % zapis wyjść
      Y1_history(:, i, n) = Y1;
      Y2_history(:, i, n) = Y2;

      % obliczanie błędu
      E = T(:, i) - Y2;
      total_error = total_error + sum(E.^2);

      % backpropagation
      delta2 = beta * E .* Y2 .* (1 - Y2);
      delta1 = beta * Y1 .* (1 - Y1) .* (W2(2:end, :) * delta2);

      % aktualizacja wag
      W2 = W2 + eta * [-1; Y1] * delta2';
      W1 = W1 + eta * [-1; X(:, i)] * delta1';
    end
    err_history(n) = total_error;
  end
end

