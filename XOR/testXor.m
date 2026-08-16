clear; clc; close all;

% Dane XOR
X = [0 0 1 1; 0 1 0 1];
T = [0 1 1 0];

% Parametry sieci
S = 2; K1 = 2; K2 = 1;
eta = 0.5; epoki = 5000;

% Inicjalizacja wag
[W1, W2] = initXor(S, K1, K2);

% Uczenie
[W1, W2, err_history, Y1_history, Y2_history] = uczXor(W1, W2, X, T, eta, epoki);

% Wyświetlanie wyników
disp('Wyniki sieci po uczeniu:');
for i = 1:size(X, 2)
  [~, Y2] = dzialajXor(W1, W2, X(:, i));
  fprintf('Wejście: [%d %d] -> Wyjście: %.4f, Oczekiwane: %d\n', X(1,i), X(2,i), Y2, T(i));
end

% Wykres błędu całkowitego
figure;
plot(1:epoki, err_history, 'LineWidth', 2);
xlabel('Epoka');
ylabel('Błąd całkowity');
title('Zmiana błędu w czasie uczenia');
grid on;

% Wykresy wyjść neuronów warstwy ukrytej
figure;
for j = 1:K1
  subplot(K1,1,j);
  plot(squeeze(Y1_history(j,1,:)), 'r', 'LineWidth', 1.5); hold on;
  plot(squeeze(Y1_history(j,2,:)), 'g', 'LineWidth', 1.5);
  plot(squeeze(Y1_history(j,3,:)), 'b', 'LineWidth', 1.5);
  plot(squeeze(Y1_history(j,4,:)), 'k', 'LineWidth', 1.5);
  xlabel('Epoka');
  ylabel(['Neuron ' num2str(j)]);
  legend('X=[0 0]','X=[0 1]','X=[1 0]','X=[1 1]');
  grid on;
end
% Dodanie tytułu zbiorczego jako zwykły tekst
subplot(K1,1,1);
title('Wyjścia neuronów warstwy ukrytej w czasie uczenia');

% Wykresy wyjścia sieci
figure;
for j = 1:K2
  plot(squeeze(Y2_history(j,1,:)), 'r', 'LineWidth', 1.5); hold on;
  plot(squeeze(Y2_history(j,2,:)), 'g', 'LineWidth', 1.5);
  plot(squeeze(Y2_history(j,3,:)), 'b', 'LineWidth', 1.5);
  plot(squeeze(Y2_history(j,4,:)), 'k', 'LineWidth', 1.5);
  xlabel('Epoka');
  ylabel('Wyjście sieci');
  legend('X=[0 0]','X=[0 1]','X=[1 0]','X=[1 1]');
  grid on;
  title('Wyjście sieci w czasie uczenia');
end


