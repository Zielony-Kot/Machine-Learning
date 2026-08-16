clear; close all; clc;

filename = 'daneSubscribesDlaOctave.csv';
train_ratio = 0.7;   % dane treningowe 70%

fid = fopen(filename, 'r');
if fid == -1
    error('Nie można otworzyć pliku', filename);
end


header = fgetl(fid);  % wczytanie i odrzucenie nagłówka (pierwszy wiersz)

% 4 kolumny tekstowe + 1 kolumna liczba
C = textscan(fid, '%s%s%s%s%d', 'Delimiter', ',', 'CollectOutput', false);
fclose(fid);

age_col    = strtrim(C{1});     % young adult, adult, gen. x, senior
sex_col       = strtrim(C{2});  % F/M
income_col    = strtrim(C{3});  % low, average, high
residence_col = strtrim(C{4});  % suburb, city, country
y_all         = C{5};           % 0/1

n = numel(y_all);
fprintf('Wczytano %d rekordów.\n', n);


% utworzenie map kategorii -> indeksy (1..K)
% dla każdej cechy lista unikalnych kategorii
[ages,    ~, age_idx]       = unique(age_col);
[sexes, ~, sex_idx]    = unique(sex_col);    % sex_idx = 1..Kg
[incomes, ~, income_idx]    = unique(income_col);
[residences, ~, residence_idx] = unique(residence_col);

% poziomy (ilość unikalnych wartości) dla każdej cechy
K_age = numel(ages);
K_sex = numel(sexes);
K_income = numel(incomes);
K_res = numel(residences);

fprintf('Kategorie:\n age: %s\n sex: %s\n income: %s\n residence: %s\n', ...
    strjoin(ages', ', '), strjoin(sexes', ', '), strjoin(incomes', ', '), strjoin(residences', ', '));

% macierz cech X (n x d) z indeksami kategorii
X = [age_idx, sex_idx, income_idx, residence_idx];  % wartości od 1 do K_j
y = y_all(:);

% podział na zbiór treningowy / testowy (losowo)
rng('default'); % powtarzalność
perm = randperm(n);
n_train = round(train_ratio * n);
train_idx = perm(1:n_train);
test_idx  = perm(n_train+1:end);

Xtrain = X(train_idx, :);
ytrain = y(train_idx);
Xtest  = X(test_idx, :);
ytest  = y(test_idx);

% trening NB (liczenie priorytetów i warunkowych prawdopodobieństw)
% dwie klasy: 0 i 1
classes = unique(ytrain);
if ~all(ismember([0;1], classes))
    warning('W zbiorze treningowym nie występują obie klasy. Sprawdź dane.');
end

% priorytety
N = numel(ytrain);
Nc0 = sum(ytrain == 0);
Nc1 = sum(ytrain == 1);
P0 = Nc0 / N;
P1 = Nc1 / N;

fprintf('Liczebności: N=%d, N0=%d, N1=%d. Priorytety: P0=%.3f P1=%.3f\n', N, Nc0, Nc1, P0, P1);

% funkcja pomocnicza do zliczania z wygładzeniem Laplace'a
% zwraca matrycę prawdopodobieństw rozmiaru (num_levels x 2) - kolumny dla klas 0 i 1
function probs = calcFeatureProbs(Xcol, ytrain, num_levels)
    % Xcol - wektor z wartościami 1..num_levels
    probs = zeros(num_levels, 2);
    for k = 1:num_levels
        % liczniki dla klasy 0 i 1
        count0 = sum((Xcol == k) & (ytrain == 0));
        count1 = sum((Xcol == k) & (ytrain == 1));
        % liczby przykładów dla danej klasy
        N0 = sum(ytrain == 0);
        N1 = sum(ytrain == 1);
        % smoothing: (count + 1) / (N_class + num_levels)
        probs(k,1) = (count0 + 1) / (N0 + num_levels);
        probs(k,2) = (count1 + 1) / (N1 + num_levels);
    end
end

% warunkowe P(feature_j = level | class)
feat1_probs = calcFeatureProbs(Xtrain(:,1), ytrain, K_age);     % age
feat2_probs = calcFeatureProbs(Xtrain(:,2), ytrain, K_sex);     % sex
feat3_probs = calcFeatureProbs(Xtrain(:,3), ytrain, K_income);  % income
feat4_probs = calcFeatureProbs(Xtrain(:,4), ytrain, K_res);     % residence

% budowa modelu (struktura)
model.P0 = P0;
model.P1 = P1;
model.feat_probs = {feat1_probs, feat2_probs, feat3_probs, feat4_probs};
model.levels = [K_age, K_sex, K_income, K_res];
model.categories = {ages, sexes, incomes, residences};

% funkcja predykcji (log-probabilities)
function ypred = predictNaiveBayes(model, Xdata)
    ntest = size(Xdata,1);
    ypred = zeros(ntest,1);
    % log priors
    logP0 = log(model.P0);
    logP1 = log(model.P1);
    for i = 1:ntest
        log_lik0 = logP0;
        log_lik1 = logP1;
        for j = 1:size(Xdata,2)
            level = Xdata(i,j);  % 1..K_j
            probs = model.feat_probs{j}; % matrix K_j x 2
            p0 = probs(level,1);
            p1 = probs(level,2);
            log_lik0 = log_lik0 + log(p0);
            log_lik1 = log_lik1 + log(p1);
        end
        % wybierz klasę o większym posteriorze (log)
        if log_lik1 > log_lik0
            ypred(i) = 1;
        else
            ypred(i) = 0;
        end
    end
end


% predykcja na zbiorze testowym i ocena
ypred = predictNaiveBayes(model, Xtest);

% macierz pomyłek
confmat = zeros(2,2); % rows = prawdziwe 0/1, cols = przewidziane 0/1
for i = 1:length(ytest)
    confmat(ytest(i)+1, ypred(i)+1) = confmat(ytest(i)+1, ypred(i)+1) + 1;
end

accuracy = sum(ypred == ytest) / length(ytest);
fprintf('Dokładność na zbiorze testowym: %.3f\n', accuracy);
fprintf('Macierz pomyłek (wiersze: prawdziwe 0/1; kolumny: przewidziane 0/1):\n');
disp(confmat);

% precision i recall dla klasy 1
tp = confmat(2,2);
fp = confmat(1,2);
fn = confmat(2,1);
precision1 = tp / (tp + fp + eps);
recall1 = tp / (tp + fn + eps);
fprintf('Dla klasy 1 -> Precision: %.3f, Recall: %.3f\n', precision1, recall1);

% przykład: przewidzenie nowego klienta
% nowy klient: gender='kobieta', age='adult', income='middle', residence='city'
new = {'adult', 'F', 'average', 'city'};

% funkcja mapująca kategorię na indeks (1..K) wg model.categories
function idx = mapCategory(catList, val)
    % catList - cell array of unique categories (strings)
    % val - string
    idx = find(strcmp(catList, val));
    if isempty(idx)
        error('Nieznana kategoria: %s', val);
    end
end

% new na wektor indeksów
nv = zeros(1,4);
nv(1) = mapCategory(model.categories{1}, new{1});
nv(2) = mapCategory(model.categories{2}, new{2});
nv(3) = mapCategory(model.categories{3}, new{3});
nv(4) = mapCategory(model.categories{4}, new{4});

pred_new = predictNaiveBayes(model, nv);
fprintf('Predykcja dla nowego klienta: subscriber = %d\n', pred_new);


