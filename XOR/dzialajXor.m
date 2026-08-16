function [Y1, Y2] = dzialajXor (W1, W2, X)
  beta = 5;       % współczynnik nachylenia funkcji sigmoidalnej
  X1 = [-1 ; X];  % dodanie biasu do wejścia
  U1 = W1' * X1;
  Y1 = 1 ./ (1 + exp (-beta * U1));  % wyjście warstwy ukrytej
  X2 = [-1 ; Y1];                    % dodanie biasu do warstwy ukrytej
  U2 = W2' * X2;
  Y2 = 1 ./ (1 + exp (-beta * U2));  % wyjście warstwy wyjściowej
end

