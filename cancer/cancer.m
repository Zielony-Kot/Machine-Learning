clear; clc; close all;

% PODSTAWOWE USTAWIENIA

csv_file = "cancerData.csv";  % plik danych
hidden_neurons = 20;          % liczba neuronów warstwy ukrytej
beta = 1.0;                   % współczynnik sigmoidy
initial_lr = 0.001;           % początkowy learning rate (LR)
momentum = 0.9;               % momentum
max_epochs = 2000;            % liczba epok
batch_size = 16;              % batch size
lr_inc = 1.01;                % tempo zwiększania LR
lr_dec = 0.5;                 % tempo zmniejszania LR
patience = 20;                % ile epok bez poprawy?
min_lr = 1e-6;                % min learning rate
max_lr = 0.1;                 % max learning rate
save_model = "mlp_weights.mat";

fprintf("Wczytywanie pliku CSV.\n");



% 1.  WCZYTANIE I PRZYGOTOWANIR PLIKU CSV

fid = fopen(csv_file, "r");
raw = textscan(fid, "%s", "Delimiter", "\n");
fclose(fid);
raw = raw{1};    % pobieranie listy linii tekstu

if !isempty(strfind(raw{1}, ";"))  % wykrycie separatora: ";" lub ","
    sep = ";";
else
    sep = ",";
end

fprintf("Separator wykryty: '%s'\n", sep);

C = cell(numel(raw), 1);   % rozbijanie każdej linijki separatorem
for i = 1:numel(raw)
    C{i} = strsplit(raw{i}, sep);
end


maxcols = max(cellfun(@numel, C));  % ujednolicenie liczby kolumn
for i = 1:numel(C)
    if numel(C{i}) < maxcols
        C{i}(end+1:maxcols) = {""};
    end
end


for i = 1:numel(C)  %usuwane cudzysłowów
    for j = 1:numel(C{i})
        C{i}{j} = strrep(C{i}{j}, "\"", "");
    end
end


if isempty(C{1}{end})    % usunięcie pustej ostatniej kolumny
    fprintf("Usuwam pustą ostatnią kolumnę.\n");
    C = cellfun(@(r) r(1:end-1), C, "UniformOutput", false);
end

header = C{1};      % nagłówki kolumn
data = C(2:end);    % dane liczbowo-tekstowe

fprintf("Wczytano %d wierszy danych.\n", rows(data));
fprintf("Nagłówki:\n");
disp(header);



% 2. WYBÓR TARGETU - diagnosis, konwersja typów

target_idx = find(strcmp(header, "diagnosis") == 1);

% kolumny wejściowe
X_cols = 1:length(header);
X_cols(target_idx) = [];

% konwersja M/B → 1/0
y = zeros(rows(data),1);
for i = 1:rows(data)
    if strcmp(data{i}{target_idx}, "M")
        y(i) = 1;
    else
        y(i) = 0;
    end
end

% konwersja X na liczby
X = zeros(rows(data), length(X_cols));
for j = 1:length(X_cols)
    col_idx = X_cols(j);
    X(:, j) = cellfun(@str2double, cellfun(@(r) r{col_idx}, data, "UniformOutput", false));
end



% 3. CZYSZCZENIE DANYCH

% mediana
for j = 1:columns(X)
    col = X(:, j);
    idx = isnan(col);
    if any(idx)
        col(idx) = median(col(~idx));
    end
    X(:, j) = col;
end

% normalizacja
mu = mean(X);
sigma = std(X);
sigma(sigma == 0) = 1;
X = (X - mu) ./ sigma;



% 4. PODZIAŁ ZBIORU DANYCH

idx1 = find(y == 1);  % malignant - złośliwy
idx0 = find(y == 0);  % benign - łagodny

idx1 = idx1(randperm(length(idx1)));
idx0 = idx0(randperm(length(idx0)));

train1 = round(0.8 * length(idx1));
train0 = round(0.8 * length(idx0));

train_idx = [idx1(1:train1); idx0(1:train0)];
test_idx  = [idx1(train1+1:end); idx0(train0+1:end)];

train_idx = train_idx(randperm(length(train_idx)));
test_idx  = test_idx(randperm(length(test_idx)));

X_train = X(train_idx, :);
y_train = y(train_idx);

X_test = X(test_idx, :);
y_test = y(test_idx);

fprintf("Train: %d próbek, Test: %d próbek\n", rows(X_train), rows(X_test));



% 5. INICJALIZACJA WAG

in_dim = columns(X_train);
hidden_dim = hidden_neurons;
out_dim = 1;

W1 = randn(hidden_dim, in_dim) * sqrt(2/(in_dim+hidden_dim));
b1 = zeros(hidden_dim,1);

W2 = randn(out_dim, hidden_dim) * sqrt(2/(hidden_dim+out_dim));
b2 = zeros(out_dim,1);

vW1 = zeros(size(W1));
vb1 = zeros(size(b1));
vW2 = zeros(size(W2));
vb2 = zeros(size(b2));



% 6. FUNKCJE sigmoid i BCE-loss

sigmoid = @(x) 1 ./ (1 + exp(-beta*x));
sigmoid_d = @(a) beta * a .* (1 - a);

bce_loss = @(y, yhat) -(1/length(y)) * sum(y .* log(yhat) + (1-y).*log(1-yhat));



% 7. TRENING

loss_hist = zeros(max_epochs,1);
lr = initial_lr;
best_loss = Inf;
no_improve = 0;

fprintf("Start treningu:\n");

for epoch = 1:max_epochs

    idx = randperm(rows(X_train));
    Xs = X_train(idx,:);
    ys = y_train(idx);

    epoch_loss = 0;
    batches = ceil(rows(X_train)/batch_size);

    for b = 1:batches
        i1 = (b-1)*batch_size+1;
        i2 = min(b*batch_size, rows(X_train));

        Xb = Xs(i1:i2,:);
        yb = ys(i1:i2)';

        B = rows(Xb);

        % forward propagation
        Z1 = W1 * Xb' + b1;
        A1 = sigmoid(Z1);

        Z2 = W2 * A1 + b2;
        A2 = sigmoid(Z2);

        % clipping (!!! - eliminuje log(0) i NaN)
        A2 = min(max(A2, 1e-8), 1-1e-8);

        batch_loss = bce_loss(yb, A2);
        epoch_loss += batch_loss * B;

        % backpropagation
        dZ2 = A2 - yb;
        dW2 = (1/B) * (dZ2 * A1');
        db2 = (1/B) * sum(dZ2, 2);

        dA1 = W2' * dZ2;
        dZ1 = dA1 .* sigmoid_d(A1);
        dW1 = (1/B) * (dZ1 * Xb);
        db1 = (1/B) * sum(dZ1, 2);

        % momentum - update!
        vW2 = momentum*vW2 - lr*dW2;
        vb2 = momentum*vb2 - lr*db2;
        vW1 = momentum*vW1 - lr*dW1;
        vb1 = momentum*vb1 - lr*db1;

        W2 += vW2;
        b2 += vb2;
        W1 += vW1;
        b1 += vb1;
    end

    epoch_loss /= rows(X_train);
    loss_hist(epoch) = epoch_loss;

    % adaptacyjny LR
    if epoch_loss < best_loss - 1e-7
        best_loss = epoch_loss;
        no_improve = 0;
        lr = min(lr*lr_inc, max_lr);
    else
        no_improve += 1;
        if no_improve >= patience
            lr = max(lr*lr_dec, min_lr);
            no_improve = 0;
        end
    end

    if mod(epoch,50)==0
        fprintf("Epoka %4d | loss=%.6f | lr=%.6f\n", epoch, epoch_loss, lr);
    end
end



% 8. TESTOWANIE

Z1 = W1*X_test' + b1;
A1 = sigmoid(Z1);

Z2 = W2*A1 + b2;
A2 = sigmoid(Z2);
A2 = min(max(A2, 1e-8), 1-1e-8);

y_pred = double(A2' >= 0.5);

accuracy = mean(y_pred == y_test);

fprintf("\nWYNIKI NA TEŚCIE:\n");
fprintf("Accuracy: %.4f\n", accuracy);

tp = sum((y_test==1)&(y_pred==1));
fp = sum((y_test==0)&(y_pred==1));
fn = sum((y_test==1)&(y_pred==0));
tn = sum((y_test==0)&(y_pred==0));

fprintf("Confusion matrix:\n");
fprintf("TP=%d  FP=%d  FN=%d  TN=%d\n", tp, fp, fn, tn);



% 9. ZAPIS MODELU

save(save_model, "W1","b1","W2","b2","mu","sigma","beta");
fprintf("Model zapisano do %s\n", save_model);



% 10. WYKRES

figure;
plot(loss_hist(1:epoch), "LineWidth", 2);
xlabel("Epoka");
ylabel("Loss (BCE)");
title("Krzywa błędu");
grid on;
saveas(gcf, "mlp_loss.png");

fprintf("Koniec\n");

