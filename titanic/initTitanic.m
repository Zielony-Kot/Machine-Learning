function [W1, W2] = initTitanic(S, K1, K2)
    % S - liczba wejść
    % K1 - liczba neuronów warstwy ukrytej
    % K2 - liczba neuronów warstwy wyjściowej

    % Wagi W1: (S+1) x K1. (+1 na bias)
    W1 = rand(S + 1, K1) * 0.2 - 0.1;

    % Wagi W2: (K1+1) x K2. (+1 na bias)
    W2 = rand(K1 + 1, K2) * 0.2 - 0.1;

end
