%--------------------------------------------------------------------------
% Addestramento di una rete neurale mediante Massima Verosimiglianza
% con il Metodo del Gradiente (Salita del Gradiente).
%--------------------------------------------------------------------------
clear; clc; close all;

rng(42); % Fissa il seme per garantire la riproducibilita' esatta dei risultati

%% 1. CARICAMENTO DEL DATASET (LOCALE TXT/CSV O DOWNLOAD UCI)
nome_file_txt    = 'data_banknote_authentication.txt';
nome_file_kaggle = 'BankNote_Authentication.csv';
url_uci = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt';

if isfile(nome_file_txt)
    fprintf('Caricamento del dataset locale: %s\n', nome_file_txt);
    dati = readmatrix(nome_file_txt);
elseif isfile(nome_file_kaggle)
    fprintf('Caricamento del dataset locale Kaggle: %s\n', nome_file_kaggle);
    dati = readmatrix(nome_file_kaggle);
else
    fprintf('File locale non trovato. Scaricamento automatico da UCI...\n');
    dati = readmatrix(url_uci);
end

% Rimozione di eventuali righe di intestazione (valori NaN)
dati = dati(~any(isnan(dati), 2), :);

% Trasposizione: ogni colonna i rappresenta un vettore di input x_i in R^4
X_tot = dati(:, 1:4)'; % Matrice 4 x 1372 (variance, skewness, curtosis, entropy)
y_tot = dati(:, 5)';   % Vettore 1 x 1372 con risposte osservate y_i in {0, 1}
N_tot = size(X_tot, 2);

n_c0 = sum(y_tot == 0);
n_c1 = sum(y_tot == 1);

fprintf('Dataset caricato: N = %d osservazioni, d = %d caratteristiche.\n', N_tot, size(X_tot, 1));
fprintf(' - Classe 0 (Banconote autentiche)   : %d (%.2f%%)\n', n_c0, (n_c0 / N_tot) * 100);
fprintf(' - Classe 1 (Banconote contraffatte) : %d (%.2f%%)\n\n', n_c1, (n_c1 / N_tot) * 100);

% Stampa delle statistiche descrittive riportate nella Sezione 4.1 della tesina
nomi_var = {'x_1 (variance)', 'x_2 (skewness)', 'x_3 (curtosis)', 'x_4 (entropy)'};
fprintf('--- STATISTICHE DESCRITTIVE SULL''INTERO CAMPIONE (N = %d) ---\n', N_tot);
fprintf('%-16s | %10s | %10s | %10s | %10s\n', 'Caratteristica', 'Media', 'Dev. Std.', 'Minimo', 'Massimo');
fprintf('--------------------------------------------------------------------\n');
for j = 1:4
    fprintf('%-16s | %10.4f | %10.4f | %10.4f | %10.4f\n', ...
        nomi_var{j}, mean(X_tot(j, :)), std(X_tot(j, :), 0), min(X_tot(j, :)), max(X_tot(j, :)));
end
fprintf('\n');

%% 2. SEPARAZIONE STRATIFICATA TRA DATASET DI ADDESTRAMENTO E DI TEST
% 80% per stimare theta (D_train), 20% messo da parte per la verifica (D_test)
idx_c0 = find(y_tot == 0);
idx_c1 = find(y_tot == 1);

idx_c0 = idx_c0(randperm(length(idx_c0)));
idx_c1 = idx_c1(randperm(length(idx_c1)));

n_tr0 = round(0.80 * length(idx_c0));
n_tr1 = round(0.80 * length(idx_c1));

idx_train = [idx_c0(1:n_tr0), idx_c1(1:n_tr1)];
idx_test  = [idx_c0(n_tr0+1:end), idx_c1(n_tr1+1:end)];

idx_train = idx_train(randperm(length(idx_train)));
idx_test  = idx_test(randperm(length(idx_test)));

% Dataset D_train per la stima di massima verosimiglianza
X_train_raw = X_tot(:, idx_train);
y_train     = y_tot(:, idx_train);
n_tr        = length(y_train);

% Secondo dataset indipendente D_test (salvato su file per il secondo script)
X_test_raw  = X_tot(:, idx_test);
y_test      = y_tot(:, idx_test);
save('dataset_test_indipendente.mat', 'X_test_raw', 'y_test');

% Standardizzazione degli input calcolata ESCLUSIVAMENTE su D_train (Eq. 37)
mu_tr   = mean(X_train_raw, 2);
s_tr    = std(X_train_raw, 0, 2);
X_train = (X_train_raw - mu_tr) ./ s_tr;

%% 3. ARCHITETTURA E PARAMETRIZZAZIONE DELLA RETE (4 -> 10 -> 6 -> 1)
d0 = 4;  % Strato di ingresso
d1 = 10; % Primo strato nascosto, attivazione tanh
d2 = 6;  % Secondo strato nascosto, attivazione tanh
d3 = 1;  % Strato di uscita, attivazione logistica

% Inizializzazione delle matrici dei pesi W^(l) e dei vettori di bias b^(l)
W1 = randn(d1, d0) * sqrt(1 / (d0 + d1));   b1 = zeros(d1, 1);
W2 = randn(d2, d1) * sqrt(1 / (d1 + d2));   b2 = zeros(d2, 1);
W3 = randn(d3, d2) * sqrt(1 / (d2 + d3));   b3 = zeros(d3, 1);

% Numero totale di parametri liberi P (Eq. 11)
P = numel(W1) + numel(b1) + numel(W2) + numel(b2) + numel(W3) + numel(b3);
fprintf('Rete neurale inizializzata: architettura %d -> %d -> %d -> %d (P = %d parametri)\n\n', ...
    d0, d1, d2, d3, P);

%% 4. STIMA DI MASSIMA VEROSIMIGLIANZA CON IL METODO DEL GRADIENTE
epoche = 1500;
eta    = 0.001; % Lunghezza del passo (tasso di apprendimento)

storia_logL = zeros(1, epoche);
storia_acc  = zeros(1, epoche);

fprintf('--- STIMA DI MASSIMA VEROSIMIGLIANZA SU D_train (n_tr = %d) ---\n', n_tr);
fprintf('%6s | %20s | %15s\n', 'Epoca', 'Log-Verosimiglianza', 'Acc. Train (%)');
fprintf('-----------------------------------------------------\n');

for ep = 1:epoche
    % 4.1 Propagazione in avanti (Eq. 5, Eq. 20 ed Eq. 38 della tesina)
    a0 = X_train;
    
    z1 = W1 * a0 + b1;
    a1 = tanh(z1);                % Uscita 1° strato nascosto (10 x n_tr)
    
    z2 = W2 * a1 + b2;
    a2 = tanh(z2);                % Uscita 2° strato nascosto (6 x n_tr)
    
    z3 = W3 * a2 + b3;            % Pre-attivazione finale (1 x n_tr)
    q  = 1 ./ (1 + exp(-z3));     % Probabilita' P_theta(Y_i = 1 | x_i) (Eq. 20)
    
    % 4.2 Valutazione della Log-Verosimiglianza log L_theta(D_train) (Eq. 23)
    q_clip = min(max(q, 1e-15), 1 - 1e-15); % Evita log(0) e 0*log(0) = NaN
    logL   = sum(y_train .* log(q_clip) + (1 - y_train) .* log(1 - q_clip));
    
    y_pred_tr = double(q >= 0.5);
    acc_tr    = mean(y_pred_tr == y_train) * 100;
    
    storia_logL(ep) = logL;
    storia_acc(ep)  = acc_tr;
    
    if ismember(ep, [1, 25, 100, 300, 750, 1500])
        fprintf('%6d | %20.2f | %14.2f%%\n', ep, logL, acc_tr);
    end
    
    % 4.3 Derivate parziali esatte della Log-Verosimiglianza (Eq. 26 ed Eq. 39)
    delta3 = y_train - q;                   % delta_i^(3) = y_i - q_i (1 x n_tr)
    dW3    = delta3 * a2';                  % d(logL) / dW^(3) (1 x 6)
    db3    = sum(delta3, 2);                % d(logL) / db^(3) (1 x 1)
    
    % Derivata di tanh(z) = 1 - tanh^2(z) = 1 - a.^2
    delta2 = (W3' * delta3) .* (1 - a2.^2); % delta_i^(2) (6 x n_tr)
    dW2    = delta2 * a1';                  % d(logL) / dW^(2) (6 x 10)
    db2    = sum(delta2, 2);                % d(logL) / db^(2) (6 x 1)
    
    delta1 = (W2' * delta2) .* (1 - a1.^2); % delta_i^(1) (10 x n_tr)
    dW1    = delta1 * a0';                  % d(logL) / dW^(1) (10 x 4)
    db1    = sum(delta1, 2);                % d(logL) / db^(1) (10 x 1)
    
    % 4.4 Aggiornamento dei parametri con il Metodo del Gradiente (salita)
    W1 = W1 + eta * dW1;   b1 = b1 + eta * db1;
    W2 = W2 + eta * dW2;   b2 = b2 + eta * db2;
    W3 = W3 + eta * dW3;   b3 = b3 + eta * db3;
end

%% 5. SALVATAGGIO DELLO STIMATORE DI MASSIMA VEROSIMIGLIANZA theta_hat
save('rete_addestrata_MV.mat', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3', 'mu_tr', 's_tr');
fprintf('\nStimatore di MV theta_hat salvato in "rete_addestrata_MV.mat".\n');
fprintf('Secondo dataset indipendente salvato in "dataset_test_indipendente.mat".\n');

%% 6. GRAFICO DELL'ANDAMENTO DELLA LOG-VEROSIMIGLIANZA E DELL'ACCURATEZZA
figure('Color', 'w', 'Position', [100, 100, 900, 380]);

subplot(1, 2, 1);
plot(1:epoche, storia_logL, 'LineWidth', 1.8, 'Color', [0.1, 0.4, 0.8]);
grid on;
xlabel('Epoca');
ylabel('Log-verosimiglianza \log L_\theta(D_{train})');
title('Massimizzazione della Log-Verosimiglianza');

subplot(1, 2, 2);
plot(1:epoche, storia_acc, 'LineWidth', 1.8, 'Color', [0.2, 0.65, 0.3]);
grid on;
ylim([40, 102]);
xlabel('Epoca');
ylabel('Accuratezza su D_{train} (%)');
title('Andamento dell''Accuratezza in Addestramento');