function [W1, W2] = initXor (S, K1, K2)
  W1 = rand(S + 1,K1) * 0.2 - 0.1;  % wagi wejścia -> warstwa ukryta (+ bias)
  W2 = rand(K1 + 1, K2) * 0.2 - 0.1;   % wagi warstwa ukryta -> wyjście (+ bias)

end

  % S - liczba wejść
  % K1 - liczba neuronów w warstwie ukrytej
  % K2 - liczba neuronów w warstwie wyjściowej
