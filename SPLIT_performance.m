function [model,report,reference] = SPLIT_performance(X,Y,V,Yv,mode)
%SPLIT_PERFORMANCE Choose one SPLIT1 fit by validation AUC and accuracy.
% X and V are aligned row cells of training and validation views. Y and
% Yv contain signed binary labels in columns. Shuffle training rows jointly
% before fitting. Use SPLIT_predict with the returned model and raw views.
% Default mode 'full' includes a terminal 256-landmark control. The optional
% 'compact' mode used for budget refits compares only basic and unit maps
% with a cap of 120 updates per map and 512 landmarks per view. The third
% output then holds the terminal basic fit. Neither mode masks inputs.
restorePath = setup_SPLIT('core'); %#ok<NASGU>
if nargin<5, mode = 'full'; end
if isa(mode,'string') && isscalar(mode), mode = char(mode); end
if ~ischar(mode) || ~isrow(mode) || ~any(strcmp(mode,{'full','compact'}))
    error('SPLIT:Mode','Choose full or compact.');
end
compact = strcmp(mode,'compact');
if ~iscell(X) || ~isrow(X) || isempty(X) || ~iscell(V) || ~isequal(size(X),size(V))
    error('SPLIT:Views','Use matching 1-by-V cells of views.');
end
T = size(Y,2);
if ~valid(Y,size(X{1},1),T) || ~valid(Yv,size(V{1},1),T) || size(Y,1)<2
    error('SPLIT:Labels','Align signed binary labels with at least two training rows and one validation row.');
end
Y = full(double(Y));
Yv = full(double(Yv));
mu = mean(Y,1);
best = -Inf;
chosen = 0;
baseline = 0;
trace = struct([]);
steps = 0;
% Checkpoints share a trajectory. The full reference run also supplies
% the short 256-landmark fits. Skip redundant maps for small training sets.
limits = [256 0 512];
if size(Y,1)<=256, limits = limits(1:2); end
if compact, limits = [0 512]; end
for fit = 1:numel(limits)
    limit = limits(fit);
    if limit==0
        [Z,map] = split_map(X,'basic');
        offset = zeros(1,T);
        rows = setdiff(1:sum(map.width+1),cumsum(map.width+1));
    else
        [Z,map] = split_map(X,'unit',limit);
        offset = mu;
        rows = 1:sum(cellfun('size',Z,2));
    end
    Zv = split_map(V,map);
    D = [Zv{:}]/numel(Zv);
    targets = num2cell(bsxfun(@minus,Y,offset),1).';
    cap = 120;
    if fit==1 && ~compact, cap = 500; end
    k = min(size(D,2),max(1,round(.9*T)));
    params = struct('lambda1',1,'lambda2',10,'eta',10,'numK',k, ...
        'flagA',false,'flagB',true,'flagRho','line','nIter',cap, ...
        'absTol',1e-5,'shared',true,'balance',true,'revive',true);
    opts = params;
    points = [15 30 60 120 240];
    opts.checkpoints = points(points<cap);
    opts.stopFcn = @observe;
    [theta,stats] = SPLIT_train(repmat(Z,T,1),targets,opts);
    steps = steps+stats.iterations;
    scorePoint(theta,stats.iterations,stats,stats.status);
end
report = struct('trace',trace,'selected',chosen,'reference',baseline,'totalSteps',steps);

    function stop = observe(w,it,factors)
        scorePoint(w,it,factors,'checkpoint');
        stop = false;
    end

    function scorePoint(w,it,factors,status)
        scores = bsxfun(@plus,D*w,offset);
        threshold = split_calibrate(Yv,scores,mu);
        [auc,acc] = split_metrics(Yv,scores,threshold);
        score = acc;
        if isfinite(auc), score = score+auc; end
        entry = struct('profile',map.name,'limit',limit,'iteration',it, ...
            'status',status,'auc',auc,'acc',acc,'score',score, ...
            'threshold',threshold,'activeRows',nnz(any(w(rows,:)~=0,2)), ...
            'rows',numel(rows),'activeA',nnz(factors.A(rows,:)), ...
            'entriesA',numel(rows)*k,'activeB',nnz(factors.B),'entriesB',numel(factors.B));
        if isempty(trace), trace = entry; else, trace(end+1) = entry; end
        control = fit==1 && ~strcmp(status,'checkpoint');
        if score>best || control
            candidate = struct('map',map,'params',params,'theta',w, ...
                'offset',offset,'threshold',threshold,'iteration',it, ...
                'A',factors.A,'B',factors.B,'H',factors.H);
            candidate.params.nIter = it;
            if control
                reference = candidate;
                baseline = numel(trace);
            end
            if score>best
                best = score;
                model = candidate;
                chosen = numel(trace);
            end
        end
    end
end

function ok = valid(y,n,T)
ok = isnumeric(y) && isreal(y) && ~isempty(y) && isequal(size(y),[n T]) ...
    && all(y(:)==1 | y(:)==-1);
end
