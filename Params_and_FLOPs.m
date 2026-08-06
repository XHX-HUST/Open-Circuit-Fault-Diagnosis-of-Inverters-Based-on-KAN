clc; clear; close all;

%% Parameter Quantity and FLOPs Calculation
ii = 1;

%% Unpruned KAN (No affine transformation on output nodes)
if ii == 1
    G = 3;
    k = 3;
    INPUT_DIM = 2;     
    OUTPUT_DIM = 4;    
    HIDDEN_DIM = INPUT_DIM*OUTPUT_DIM;

    % 1. Calculate total parameter quantity
    params = HIDDEN_DIM*(G+k);

    % 2. Calculate FLOPs (Strictly consistent with theoretical formula)
    M = 1;  % [Custom] FLOPs for single activation function
    flops_linear1 = (INPUT_DIM-1)*OUTPUT_DIM;         % Hidden layer to output layer 
    flops_linear2 = INPUT_DIM*(9*k*(G+1.5*k)-4.5*k);  % B-spline basis B(x), related to input dimension
    flops_linear3 = HIDDEN_DIM*(2*G+2*k-1);           % Coefficient product Ci*B(x), related to hidden dimension
    flops_linear4 = INPUT_DIM*M;                      % SiLU activation siLU(x), related to input dimension
    flops_linear5 = HIDDEN_DIM*3;                     % Spline weight function phi(x), related to hidden dimension
    total_flops = flops_linear1 + flops_linear2 + flops_linear3 + flops_linear4 + flops_linear5;  % Total computational FLOPs
end

%% MLP (Fully Connected Network)
if ii == 2
    INPUT_DIM = 2;
    HIDDEN_DIM = 32;
    OUTPUT_DIM = 4;

    % 1. Calculate total parameter quantity
    params = (INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM) + (HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM);

    % 2. Calculate FLOPs
    M = 1;  % [Custom] FLOPs for single activation function
    flops_linear1 = 2 * INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM;  % Input layer to hidden layer
    flops_activation = HIDDEN_DIM * M;                        % Activation function computation
    flops_linear2 = 2 * HIDDEN_DIM * OUTPUT_DIM + OUTPUT_DIM; % Hidden layer to output layer
    total_flops = flops_linear1 + flops_activation + flops_linear2;  % Total computational FLOPs
end

%% ELM (Fully Connected Extreme Learning Machine)
if ii == 3
    INPUT_DIM = 6;
    HIDDEN_DIM = 60;
    OUTPUT_DIM = 22;

    % 1. Calculate total parameter quantity
    params = (INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM) + (HIDDEN_DIM * OUTPUT_DIM);

    % 2. Calculate FLOPs
    M = 1;  % [Custom] FLOPs for single activation function
    flops_linear1 = 2 * INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM;  % Input layer to hidden layer
    flops_activation = HIDDEN_DIM * M;                        % Activation function computation
    flops_linear2 = 2 * HIDDEN_DIM * OUTPUT_DIM; % Hidden layer to output layer
    total_flops = flops_linear1 + flops_activation + flops_linear2;  % Total computational FLOPs

end

%% RVFL (Fully Connected Random Vector Functional Link Network)
if ii == 4
    INPUT_DIM = 30*3;
    HIDDEN_DIM = 1300;
    OUTPUT_DIM = 31;

    % 1. Calculate total parameter quantity
    params = (INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM) + (HIDDEN_DIM * OUTPUT_DIM)+ (INPUT_DIM * OUTPUT_DIM);

    % 2. Calculate FLOPs
    M = 1;  % [Custom] FLOPs for single activation function
    flops_linear1 = 2 * INPUT_DIM * HIDDEN_DIM + HIDDEN_DIM;  % Input layer to hidden layer
    flops_activation = HIDDEN_DIM * M;                        % Activation function computation
    flops_linear2 = 2 * HIDDEN_DIM * OUTPUT_DIM + 2 * INPUT_DIM * OUTPUT_DIM; % Hidden layer concatenated direct link to output layer
    total_flops = flops_linear1 + flops_activation + flops_linear2;  % Total computational FLOPs
end