clc; clear all; close all;

DATA_FILE = "train_processed.csv";

% PARAMETRY
K1 = 30;        % neurony ukryte
K2 = 1;         % wyjście
BETA = 1;       % siła sigmoidy
lr = 0.01;      % learning rate
epochs = 5000;  % liczba epok
batch_size = 128; % mini-batch

% WCZYTYWANIE DANYCH
fprintf("Wczytywanie danych...\n");
data = csvread(DATA_FILE, 1, 0);

T_all = data(:,1)';
P_all = data(:,2:end)';

[S, N] = size(P_all);
fprintf("Cech: %d, próbek: %d\n", S, N);

% NORMALIZACJA MIN-MAX
for i = 1:S
    mn = min(P_all(i,:));
    mx = max(P_all(i,:));
    if mx > mn
        P_all(i,:) = (P_all(i,:) - mn) / (mx - mn);
    else
        P_all(i,:) = 0.5;
    end
end

% PODZIAŁ TRENINGOWY/TESTOWY 80/20
perm = randperm(N);
N_train = round(0.8*N);

idx_tr = perm(1:N_train);
idx_te = perm(N_train+1:end);

P_tr = P_all(:, idx_tr);
T_tr = T_all(idx_tr);

P_te = P_all(:, idx_te);
T_te = T_all(idx_te);

fprintf("Train: %d  | Test: %d\n", length(idx_tr), length(idx_te));

% INICJALIZACJA WAG
[W1, W2] = initTitanic(S, K1, K2);

% HISTORIE BŁĘDÓW
mse_hist = zeros(1, epochs);
d1_hist = zeros(1, epochs);
d2_hist = zeros(1, epochs);

fprintf("\nSTART UCZENIA...\n");

for ep = 1:epochs

    order = randperm(N_train);

    mse_acc = 0;
    d1_acc = 0;
    d2_acc = 0;
    cnt = 0;

    % PĘTLA TRENINGOWA
    for start = 1:batch_size:N_train

        batch_idx = order(start : min(start+batch_size-1, N_train));

        Pb = P_tr(:, batch_idx);
        Tb = T_tr(batch_idx);

        % mini-batch update
        [W1, W2] = uczTitanic(W1, W2, Pb, Tb, lr, BETA);

        % forward batch
        nb = length(batch_idx);
        A2b = zeros(1, nb);
        A1b = zeros(K1, nb);

        for k = 1:nb
            [A1b(:,k), A2b(k)] = dzialajTitanic(W1, W2, Pb(:,k), BETA);
        end

        mse_acc += mean((Tb - A2b).^2);
        d2_acc += mean(abs(A2b - Tb));

        D1b = zeros(K1, nb);
        W2nb = W2(2:end,:);
        for k = 1:nb
            D1b(:,k) = (W2nb*(A2b(k)-Tb(k))) .* (BETA * A1b(:,k) .* (1-A1b(:,k)));
        end
        d1_acc += mean(mean(abs(D1b)));

        cnt++;
    end

    mse_hist(ep) = mse_acc/cnt;
    d1_hist(ep) = d1_acc/cnt;
    d2_hist(ep) = d2_acc/cnt;

    if mod(ep, epochs/10) == 0
        fprintf("Ep %d/%d | MSE=%.4f | D1=%.5f | D2=%.5f\n", ...
        ep, epochs, mse_hist(ep), d1_hist(ep), d2_hist(ep));
    end
end

fprintf("Uczenie zakończone.\n");
save("W_titanic.mat", "W1", "W2", "BETA");

% TEST
fprintf("Testowanie...\n");
Nt = length(idx_te);

Yt = zeros(1, Nt);

for k = 1:Nt
    [~, Yt(k)] = dzialajTitanic(W1, W2, P_te(:,k), BETA);
end

Yclass = Yt > 0.5;
acc = mean(Yclass == T_te) * 100;

fprintf("Accuracy (dokładnośc)na teście: %.2f%%\n", acc);

% WYKRESY
figure(1); plot(mse_hist, 'LineWidth',1.5); grid on;
title("MSE Titanic");
xlabel("Epoka"); ylabel("MSE");

figure(2); plot(d1_hist, 'LineWidth',1.5); grid on;
title("Średni błąd warstwy ukrytej");
xlabel("Epoka"); ylabel("|D1|");

figure(3); plot(d2_hist, 'LineWidth',1.5); grid on;
title("Średni błąd warstwy wyjściowej");
xlabel("Epoka"); ylabel("|D2|");
















