%--------------------------------------------------------------------------
% FILE 2: applicazione_rete_nuovo_dataset.m
% Applicazione della rete neurale pre-addestrata a nuovi dataset
%--------------------------------------------------------------------------

clear; clc; close all;

rng(100); % Seme per la simulazione del rumore strumentale sul terzo dataset

%% 1. CARICAMENTO DELLA RETE PRE-ADDESTRATA 
if ~isfile('rete_addestrata_MV.mat') || ~isfile('dataset_test_indipendente.mat')
    error('Eseguire prima lo script "addestramento_rete_MV.m" per generare la rete!');
end

modello = load('rete_addestrata_MV.mat');
fprintf('Rete pre-addestrata caricata con successo da "rete_addestrata_MV.mat".\n');

%% 2. APPLICAZIONE AL SECONDO DATASET REALE INDIPENDENTE (D_test)
dati_test  = load('dataset_test_indipendente.mat');
X_test_raw = dati_test.X_test_raw;
y_test     = dati_test.y_test;
n_test     = length(y_test);

% Propagazione in avanti sulla rete pre-addestrata (nessun addestramento)
[q_test, y_pred_test, ~] = applica_rete_preaddestrata(X_test_raw, modello);

% Calcolo della log-verosimiglianza e dell'accuratezza sul nuovo dataset D_test
q_clip_test = min(max(q_test, 1e-15), 1 - 1e-15);
logL_test   = sum(y_test .* log(q_clip_test) + (1 - y_test) .* log(1 - q_clip_test));
acc_test    = mean(y_pred_test == y_test) * 100;

% Matrice di confusione
VN = sum((y_test == 0) & (y_pred_test == 0)); % Autentiche classificate Autentiche
FP = sum((y_test == 0) & (y_pred_test == 1)); % Autentiche classificate Contraffatte
FN = sum((y_test == 1) & (y_pred_test == 0)); % Contraffatte classificate Autentiche
VP = sum((y_test == 1) & (y_pred_test == 1)); % Contraffatte classificate Contraffatte

fprintf('=== 1. VALUTAZIONE SUL SECONDO DATASET INDIPENDENTE D_test (n = %d) ===\n', n_test);
fprintf('Log-verosimiglianza su D_test : %.2f\n', logL_test);
fprintf('Accuratezza di classificazione: %.2f%% (%d su %d corrette)\n', acc_test, VN+VP, n_test);
fprintf('Matrice di confusione         :\n');
fprintf('   Osservata 0 (Autentica)    -> Predetta 0: %3d | Predetta 1: %3d\n', VN, FP);
fprintf('   Osservata 1 (Contraffatta) -> Predetta 0: %3d | Predetta 1: %3d\n\n', FN, VP);

%% 3. APPLICAZIONE A UN TERZO DATASET CON RUMORE STRUMENTALE (D_ext)
% Simuliamo l'acquisizione di n_ext = 200 banconote tramite un secondo
% lettore ottico affetto da un disturbo gaussiano
n_ext   = 200;
idx_ext = randperm(n_test, n_ext);

alpha        = 0.15;
sigma_rumore = alpha * modello.s_tr; % Vettore 4 x 1 delle dev. std. del rumore

rumore  = sigma_rumore .* randn(size(X_test_raw, 1), n_ext);


X_ext_raw = X_test_raw(:, idx_ext) + rumore;
y_ext     = y_test(:, idx_ext);

[q_ext, y_pred_ext, ~] = applica_rete_preaddestrata(X_ext_raw, modello);

q_clip_ext = min(max(q_ext, 1e-15), 1 - 1e-15);
logL_ext   = sum(y_ext .* log(q_clip_ext) + (1 - y_ext) .* log(1 - q_clip_ext));
acc_ext    = mean(y_pred_ext == y_ext) * 100;

fprintf('=== 2. APPLICAZIONE AL TERZO DATASET PERTURBATO D_ext (n = %d) ===\n', n_ext);
fprintf('Log-verosimiglianza su D_ext  : %.2f\n', logL_ext);
fprintf('Accuratezza su D_ext          : %.2f%% (%d su %d corrette)\n\n', ...
    acc_ext, sum(y_pred_ext == y_ext), n_ext);


%% 4. GRAFICO DELLA SEPARAZIONE DELLE PROBABILITA' SUI NUOVI DATASET
figure('Color', 'w', 'Position', [120, 120, 900, 380]);

subplot(1, 2, 1);
histogram(q_test(y_test == 0), 20, 'FaceColor', [0.2, 0.6, 0.3], 'DisplayName', 'Classe 0 (Autentiche)');
hold on;
histogram(q_test(y_test == 1), 20, 'FaceColor', [0.85, 0.2, 0.2], 'DisplayName', 'Classe 1 (Contraffatte)');
grid on;
xlabel('Probabilita'' prevista q = f(x, \theta)');
ylabel('Frequenza assoluta');
title('Secondo Dataset Indipendente D_{test}');
legend('Location', 'north');

subplot(1, 2, 2);
histogram(q_ext(y_ext == 0), 20, 'FaceColor', [0.2, 0.6, 0.3], 'DisplayName', 'Classe 0 (Autentiche)');
hold on;
histogram(q_ext(y_ext == 1), 20, 'FaceColor', [0.85, 0.2, 0.2], 'DisplayName', 'Classe 1 (Contraffatte)');
grid on;
xlabel('Probabilita'' prevista q = f(x, \theta)');
ylabel('Frequenza assoluta');
title('Terzo Dataset con Rumore D_{ext}');
legend('Location', 'north');

%% FUNZIONE DI INFERENZA (SOLA PROPAGAZIONE IN AVANTI CON PESI FISSI)
function [q, y_pred, z3] = applica_rete_preaddestrata(X_raw, mod)
    % 1. Normalizzazione con media e deviazione standard del training set
    a0 = (X_raw - mod.mu_tr) ./ mod.s_tr;
    
    % 2. Propagazione attraverso gli strati nascosti 
    a1 = tanh(mod.W1 * a0 + mod.b1);
    a2 = tanh(mod.W2 * a1 + mod.b2);
    
    % 3. Calcolo della pre-attivazione finale e probabilita' logistica 
    z3 = mod.W3 * a2 + mod.b3;
    q  = 1 ./ (1 + exp(-z3));
    
    % 4. Regola di decisione a soglia 0.5
    y_pred = double(q >= 0.5);
end