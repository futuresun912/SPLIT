function results = benchmark_tuning(folder,seeds,trials)
%BENCHMARK_TUNING Compare initializations and stopping on NUS-Object.
% Pass the raw NUS-WIDE-OBJECT folder containing Train features and labels.
% Example: results = benchmark_tuning('data',701:705,8);
% Omit trials for the three MATLAB-only comparisons. Use 8 to include
% Optuna. Each row of results holds one split, with one column per method.
% time is elapsed seconds for tuning, including screens and validation.
% iteration is the selected checkpoint. totalSteps counts all solver work.
if nargin<2, seeds = 701:705; end
if nargin<3, trials = 0; end
validateattributes(seeds,{'numeric'},{'real','vector','nonempty','integer','>=',0,'<=',2^32-992});
validateattributes(trials,{'numeric'},{'real','scalar','integer','>=',0,'<=',100});
if trials==1, error('tune:Trials','Use zero or at least two trials.'); end
oldPath = path;
oldState = rng;
restorePath = onCleanup(@() path(oldPath)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(oldState)); %#ok<NASGU>
addpath(fullfile(fileparts(fileparts(mfilename('fullpath'))),'utils'));
[X,labels,g] = split_dataset('object',folder);
n = max(g);
assert(n==10370 && numel(X)==5 && size(labels,2)==7,'Unexpected NUS-Object data.');
rows = @(idx) cellfun(@(x) x(idx,:),X,'UniformOutput',false);
names = {'cold','cold_early','lasso_early'};
starts = {{'cold'},{'cold'},{'lasso'}};
if trials>0
    names{4} = 'optuna_early';
    starts{4} = {'cold'};
end
results = struct([]);
fprintf('seed,method,start,iteration,totalSteps,time,auc,acc,macroF1\n');
for i = 1:numel(seeds)
    seed = double(seeds(i));
    rng(seed,'twister');
    % Keep each feature group together across all views and tasks.
    [~,perm] = sort(rand(n,1));
    rank = zeros(n,1);
    rank(perm) = (1:n).';
    [pos,idx] = sort(rank(g));
    bounds = floor(n*[.3 .6 .8]);
    l = idx(pos<=bounds(1));
    v = idx(pos>bounds(2) & pos<=bounds(3));
    test = idx(pos>bounds(3));
    L = rows(l);
    V = rows(v);
    Y = labels(l,:);
    Yv = labels(v,:);
    base = struct('offset',mean(Y,1));
    % Fix the balanced SPLIT1 configuration from SPLIT_select candidate 11.
    [~,base.map] = split_map(L,'unit');
    base.index = 11;
    base.seed = seed;
    base.params = struct('lambda1',1,'lambda2',10,'eta',10,'numK',6, ...
        'flagA',false,'flagB',true,'flagRho','line','dbFlag',false, ...
        'nIter',1000,'absTol',1e-5,'shared',true,'balance',true,'revive',false);

    models = cell(1,numel(names));
    for j = 1:numel(names)
        opts = struct('seed',seed,'cap',1000,'screen',30,'patience',2, ...
            'starts',{starts{j}},'trials',0,'checkpoints',[30 60 120 240 480 960]);
        if j==1, opts.checkpoints = []; end
        if j==4, opts.trials = double(trials); end
        timer = tic;
        [m,r] = SPLIT_tune(base,L,Y,V,Yv,opts);
        elapsed = toc(timer);
        models{j} = m;
        best = r.final(r.selected);
        results(i,j) = struct('seed',seed,'method',names{j},'start',m.start, ...
            'iteration',m.iteration,'totalSteps',r.totalSteps,'time',elapsed, ...
            'reg',best.reg,'valAUC',best.auc,'valACC',best.acc, ...
            'auc',NaN,'acc',NaN,'macroF1',NaN); %#ok<AGROW>
    end

    % All model choices, including thresholds, are fixed before testing.
    held = rows(test);
    for j = 1:numel(names)
        m = models{j};
        [~,scores] = SPLIT_predict(m,held);
        [auc,acc,detail] = split_metrics(labels(test,:),scores,m.threshold);
        results(i,j).auc = auc;
        results(i,j).acc = acc;
        results(i,j).macroF1 = detail.macroF1;
        row = results(i,j);
        fprintf('%d,%s,%s,%d,%d,%.3f,%.8f,%.8f,%.8f\n',seed,names{j},m.start, ...
            m.iteration,row.totalSteps,row.time,auc,acc,detail.macroF1);
    end
end
end
