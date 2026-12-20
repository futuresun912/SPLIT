function [model,report,controls] = SPLIT_select(X,Y,Xval,Yval,opts)
%SPLIT_SELECT Validation selection for aligned binary classification tasks.
% X and Xval are 1-by-V view cells. Y and Yval have one column per task
% with labels -1 or +1. No test input is accepted. Shuffle training rows
% jointly before calling if the examples are ordered by label or time.
% opts.mode = 'classic' (4 fits), 'basic' (6), 'no_rbf' (9) or 'full' (12).
% opts.solver = 'auto' (default) or 'release' for the same grid using
% only the classic factor updates, including on the transformed views.
% opts.calibration = 'accuracy', 'macroF1' or 'none' sets the final cut
% after model selection. See PREDICTION.md for the grid and controls.
% opts.revive=false restores the earlier balanced stopping rule.
if nargin < 5, opts = struct(); end
if isfield(opts,'maxFeatures') || isfield(opts,'preserveFactors')
    error('tune:Budget','Use SPLIT_sparse for original feature limits.');
end
if ~isfield(opts,'revive'), opts.revive = true; end
if ~isfield(opts,'seed'), opts.seed = 201; end
if ~isfield(opts,'nIter'), opts.nIter = 500; end
if ~isfield(opts,'absTol'), opts.absTol = 1e-5; end
if ~isfield(opts,'mode'), opts.mode = 'full'; end
if ~isfield(opts,'solver'), opts.solver = 'auto'; end
if ~any(strcmp(opts.solver,{'auto','release'}))
    error('SPLIT:Solver','Choose auto or release.');
end
if ~isfield(opts,'calibration'), opts.calibration = 'accuracy'; end
switch opts.mode
    case 'classic', n = 4;
    case 'basic',   n = 6;
    case 'no_rbf',  n = 9;
    case 'full',    n = 12;
    otherwise, error('SPLIT:Mode','Choose classic, basic, no_rbf or full.');
end
if ~any(strcmp(opts.calibration,{'accuracy','macroF1','none'}))
    error('SPLIT:Calibration','Choose accuracy, macroF1 or none.');
end
T = size(Y,2);
if ~iscell(X) || ~iscell(Xval) || isempty(X) || isempty(Xval) || ...
        ~validTarget(Y,size(X{1},1),T) || ~validTarget(Yval,size(Xval{1},1),T)
    error('SPLIT:Targets','Supply aligned rows with one binary column per task.');
end
old = rng;
restore = onCleanup(@() rng(old)); %#ok<NASGU>
Y = double(Y);
mu = mean(Y,1);
profiles = {'basic','basic','basic','basic','basic','basic', ...
            'bal','root','root','rbf','unit','unit'};
powers = [1 2 1 2 1 2 1 1 2 1 1 2];
ranks = [4 4 round(.7*T)*[1 1] round(.9*T)*ones(1,8)];
lambda2 = [1 1 1000 1000 10 10 10 1 1 10 10 10];
eta =     [1 1  100  100 10 10 10 1 1 10 10 10];
records = cell(1,n);
models = cell(1,n);
quality = zeros(1,n);
raw = zeros(1,n);
for i = 1:n
    if i == 1 || ~strcmp(profiles{i},profiles{i-1})
        [Z,map] = split_map(X,profiles{i});
        Zval = split_map(Xval,map);
        Dval = [Zval{:}]/numel(Zval);
        offset = mu;
        if strcmp(profiles{i},'basic'), offset = zeros(1,T); end
        targets = num2cell(bsxfun(@minus,Y,offset),1).';
    end
    K = ranks(i);
    if i > 2, K = max(1,min([K T size(Dval,2)])); end
    par = struct('lambda1',1,'lambda2',lambda2(i),'eta',eta(i),'numK',K, ...
        'flagA',powers(i)==2,'flagB',true,'flagRho','line','dbFlag',false, ...
        'nIter',opts.nIter,'absTol',opts.absTol,'shared',true, ...
        'balance',i>=5 && strcmp(opts.solver,'auto'),'revive',opts.revive);
    rng(opts.seed,'twister');
    [theta,st] = SPLIT_train(repmat(Z,T,1),targets,par);
    scores = bsxfun(@plus,Dval*theta,offset);
    [auc,acc0] = split_metrics(Yval,scores);
    [cut,cutF1,acc] = calibrate(Yval,scores,mu);
    % Undefined AUC contributes equally to all candidates.
    quality(i) = acc;
    raw(i) = acc0;
    if isfinite(auc)
        quality(i) = quality(i)+auc;
        raw(i) = raw(i)+auc;
    end
    models{i} = struct('index',i,'map',map,'theta',theta,'offset',offset, ...
        'threshold',cut,'params',par,'seed',opts.seed);
    records{i} = struct('index',i,'profile',map.name,'params',par, ...
        'validationAUC',auc,'validationAccuracy',acc,'rawAccuracy',acc0, ...
        'threshold',cut,'f1Threshold',cutF1,'iterations',st.iterations, ...
        'status',st.status,'objective',st.Fval(end),'wallTime',st.wallTime, ...
        'restarts',st.restarts,'backtracks',st.backtracks,'revivals',st.revivals);
end
report = [records{:}];
[~,best] = max(quality);
model = models{best};
switch opts.calibration
    case 'none', model.threshold = 0;
    case 'macroF1', model.threshold = report(best).f1Threshold;
end
if nargout < 3, return; end
controls.split1 = zeroCut(models{1});
controls.split2 = zeroCut(models{2});
[~,idx] = max(raw(1:4));
controls.released_grid = zeroCut(models{idx});
[~,idx] = max(quality(1:4));
controls.released_cal = models{idx};
if n >= 6
    [~,idx] = max(quality(1:6));
    controls.basic = models{idx};
end
if n >= 9
    [~,idx] = max(quality(1:9));
    controls.no_rbf = models{idx};
end
if n == 12
    [~,idx] = max(quality(7:12));
    controls.features = models{6+idx};
    controls.full_zero = zeroCut(models{best});
    controls.full = models{best};
    controls.full_f1 = models{best};
    controls.full_f1.threshold = report(best).f1Threshold;
end
end

function ok = validTarget(y,n,T)
ok = isnumeric(y) && isreal(y) && ~isempty(y) && isequal(size(y),[n T]) ...
    && all(y(:)==1 | y(:)==-1);
end

function m = zeroCut(m)
m.threshold = 0;
end

function [cut,cutF1,acc] = calibrate(Y,S,mu)
% Select one rule across tasks, with a zero-threshold tie break.
cuts = [[0;-.1;.1;-.25;.25;-.5;.5;-.75;.75]*std(S,0,1); [.2;.4;.6;.8;1]*mu];
truth = Y>0;
counts = sum(truth,1);
a = zeros(size(cuts,1),1);
f = a;
for j = 1:size(cuts,1)
    pred = bsxfun(@ge,S,cuts(j,:));
    a(j) = mean(pred(:)==truth(:));
    f(j) = mean(2*sum(pred & truth,1)./max(1,counts+sum(pred,1)));
end
[acc,i] = max(a);
[~,j] = max(f);
cut = cuts(i,:);
cutF1 = cuts(j,:);
end
