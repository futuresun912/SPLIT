% This is a demo program for the following paper: 
% 
% Multiplicative Sparse Feature Decomposition for Efficient Multi-View Multi-Task Learning
% IJCAI 2019, https://doi.org/10.24963/ijcai.2019/486
%
% The program demonstrates how SPLIT works on a multi-view multi-task dataset.
%
% Please type 'help SPLIT_train' or 'help SPLIT_test' under MATLAB prompt for more information.

rng('default')
addpath('utils','eval');

%% Set global parameter
flagRC  = true;         % classification (true) or regression (false): data generation

%% Generate the synthetic data
para = struct();
flag_design = true;
split_initGenSyn;
[data,target,para] = split_genSyn(para,flagRC);

%% Set hyper-parameters for the learner and experiment
split_initPara;

%% Experiments with random data partition
all_res = zeros(nMet,nFold);
for fold_id = 1 : nFold
    [Dtr,~,Dte] = splitData(data,target,para);
    [Dtr.Xl,Dte.X] = standardize(Dtr.Xl,Dte.X);
    [Ta,STATS]  = SPLIT_train(Dtr.Xl,Dtr.Y,opts);
    [Ypre,Yout] = SPLIT_test(Dte.X,Ta,opts);
    [all_res(:,fold_id),met_set] = evaluation(Ypre,Yout,Dte.Y,STATS.time,flagRC);
end
mean_res = squeeze(mean(all_res,2));
se_res = std(all_res,0,2) / sqrt(nFold);

%% Illustration of results
labels = strsplit(met_set);
fprintf('%-12s %12s %12s\n','Metric','Mean','Std. error');
for m = 1:nMet
    fprintf('%-12s %12.6f %12.6f\n',labels{m},mean_res(m),se_res(m));
end
