function [model,report,models] = SPLIT_tune(base,L,Y,V,Yv,opts)
%SPLIT_TUNE Select an initialization, stopping point and penalties.
% Use the same training and validation rows as in SPLIT_select.
% L and V are aligned training and validation view cells. Labels are -1/+1.
% Use a balanced line-search model. Keep classic grid winners unchanged.
% Use SPLIT_predict with the returned model. No test data enter this call.
% By default, compare three starts using training data and validation AUC
% plus calibrated accuracy. Set opts.trials >= 2 to enable Optuna.
% report.final records a checkpoint per fit. Check eligible in budget mode.
% report.totalSteps counts actual solver iterations, excluding reused steps.
% The third output holds each finalist, including rejected candidates.
% maxFeatures enables original-column constraints on a basic map.
% See SPLIT_sparse for a ready-to-use base and optional factor guards.
% See TUNING.md for options, examples, and the effect of early stopping.

if nargin<6, opts = struct(); end
solver = base.params;
if ~solver.balance || ~strcmp(solver.flagRho,'line')
    error('SPLIT:Classic','Use a balanced line-search model or keep the classic model.');
end
reg = [solver.lambda1 solver.lambda2 solver.eta];
opts = options(opts,base.seed,30,solver.nIter);
if ~iscell(L) || isempty(L) || ~iscell(V) || ~isequal(size(L),size(V)) || size(L,1)~=1
    error('tune:Views','Use matching 1-by-V cells of training and validation views.');
end
if isfield(base,'columns')
    error('tune:Base','Start a new sparse fit instead of reusing a masked model.');
end
data.limited = isfield(opts,'maxFeatures');
if data.limited
    if ~strcmp(base.map.name,'basic')
        error('tune:Mapping','Feature limits require basic coordinates. Use SPLIT_sparse.');
    end
    data.width = base.map.width;
    data.rows = setdiff(1:sum(data.width+1),cumsum(data.width+1));
    validateattributes(opts.maxFeatures,{'numeric'}, ...
        {'real','finite','scalar','integer','positive','<=',numel(data.rows)});
    data.limit = double(opts.maxFeatures);
    if ~isfield(opts,'preserveFactors'), opts.preserveFactors = true; end
    validateattributes(opts.preserveFactors,{'logical'},{'scalar'});
elseif isfield(opts,'preserveFactors')
    error('tune:Budget','Set maxFeatures to enable the factor guard.');
end
T = numel(base.offset);
checkLabels(Y,size(L{1},1),T);
checkLabels(Yv,size(V{1},1),T);
Y = full(double(Y));
data.mu = mean(Y,1);
data.offset = base.offset;
target = bsxfun(@minus,Y,base.offset);
Z = split_map(L,base.map);
Zval = split_map(V,base.map);
data.design = [Zval{:}]/numel(Zval);
data.truth = full(double(Yv));
data.X = repmat(Z,T,1);
data.y = num2cell(target,1).';

% Reuse each proxy across all regularization trials.
n = numel(opts.starts);
initial = cell(1,n);
D = [];
if ~all(strcmp(opts.starts,'cold')), D = [Z{:}]/numel(Z); end
clear Z Zval
for j = 1:n
    [initial{j},proxies(j)] = warm_proxy(D,target,opts.starts{j}); %#ok<AGROW>
end
clear D
% Score the terminal cold model before screening. It is always available
% as a feasible fallback and defines the largest deployable support.
final = struct([]);
models = {};
selected = 0;
if data.limited
    referencePoints = [];
    if any(strcmp(opts.starts,'cold')), referencePoints = opts.checkpoints; end
    [ref,theta,rawTrace] = fitOne(data,solver,[],'cold',reg,opts.cap,0,referencePoints,0);
    final = ref;
    model = pack(base,theta,ref);
    if nargout>2, models{1} = model; end
    selected = 1;
    data.limit = ref.active;
    if opts.preserveFactors, data.ceiling = ref.counts; end
    if opts.guard, data.floor = [ref.auc ref.acc]; end
end
% A single validation score per proposal keeps trial budgets matched.
screen = struct([]);
history = zeros(1,opts.trials);
for i = 1:opts.trials
    factors = [1 1 1];
    if i>1, factors = propose(opts.seed,history(1:i-1)); end
    for j = 1:n
        candidate = fitOne(data,solver,initial{j},opts.starts{j},reg.*factors, ...
            opts.screen,i-1,[],0);
        if isempty(screen), screen = candidate; else, screen(i,j) = candidate; end
    end
    history(i) = mean([screen(i,:).score]);
end
% Refit the original penalties and one challenger per initialization.
for j = 1:n
    trials = 0;
    if opts.trials>0
        scores = [screen(2:end,j).score];
        % Prefer an eligible challenger if one is already feasible.
        % Otherwise allow a later iterate to acquire a sparse support.
        if data.limited && any([screen(2:end,j).eligible])
            scores(~[screen(2:end,j).eligible]) = -Inf;
        end
        [~,best] = max(scores);
        trials(2) = best; % Trial IDs start at zero.
    end
    for id = trials
        if data.limited && id==0 && strcmp(opts.starts{j},'cold') && isempty(opts.checkpoints)
            continue  % Already scored as the terminal reference.
        end
        penalties = reg;
        if id>0, penalties = screen(id+1,j).reg; end
        cached = [];
        if data.limited && id==0 && strcmp(opts.starts{j},'cold')
            cached = rawTrace;
        end
        [r,theta] = fitOne(data,solver,initial{j},opts.starts{j},penalties, ...
            opts.cap,id,opts.checkpoints,opts.patience,cached);
        if isempty(final), final = r; else, final(end+1) = r; end %#ok<AGROW>
        fitted = pack(base,theta,r);
        if nargout>2, models{end+1} = fitted; end %#ok<AGROW>
        if data.limited && ~r.eligible, continue; end
        if opts.guard && (r.auc<final(1).auc || r.acc<final(1).acc)
            continue
        end
        if selected==0 || r.score>final(selected).score
            model = fitted;
            selected = numel(final);
        end
    end
end
total = sum([final.steps]);
if data.limited, total = total-sum([final.reusedSteps]); end
if ~isempty(screen), total = total+sum([screen.steps]); end
report = struct('options',opts,'proxies',proxies,'screen',screen, ...
    'final',final,'selected',selected,'validationHistory',history,'totalSteps',total);
if data.limited
    report.maxFeatures = data.limit;
    report.countNames = {'nativeRows','featureEntries','viewEntries'};
end
end

function fitted = pack(base,theta,r)
fitted = base;
fitted.theta = theta;
fitted.threshold = r.threshold;
fitted.start = r.start;
fitted.iteration = r.iteration;
fitted.params.lambda1 = r.reg(1);
fitted.params.lambda2 = r.reg(2);
fitted.params.eta = r.reg(3);
fitted.params.nIter = r.iteration;
if isfield(r,'active')
    fitted.columns = cell(size(base.map.width));
    first = 1;
    for j = 1:numel(fitted.columns)
        width = base.map.width(j);
        fitted.columns{j} = reshape(find(any(theta(first:first+width-1,:)~=0,2)),1,[]);
        first = first+width+1;
    end
end
end

function counts = support(w,s,data)
% Count the native factors before applying the optional deployment mask.
rows = data.rows;
native = nnz(any(w(rows,:)~=0,2));
counts = [native nnz(s.A(rows,:)) nnz(s.B)];
end

function [w,counts,active] = restrictRows(w,s,data)
if isstruct(s)
    counts = support(w,s,data);
else
    counts = s;  % Replay counts from the same accepted checkpoint.
end
rows = data.rows;
native = counts(1);
active = min(native,data.limit);
if active<native
    norms = zeros(numel(rows),1);
    for j = 1:size(w,2)
        norms = hypot(norms,w(rows,j));
    end
    [~,idx] = sort(norms,'descend');
    w(rows(idx(active+1:end)),:) = 0;
end
end

function [record,weights,rawTrace] = fitOne(data,o,proxy,start,reg,budget,id,points,patience,cached)
% The callback is local to this fit. It never becomes part of the model.
o.nIter = budget;
o.initTheta = proxy;
trace = struct([]);
best = 0;
stale = 0;
weights = [];
capture = nargout==3;
rawTrace = [];
sizes = {};
reuse = nargin==10 && ~isempty(cached);
if reuse
    % The terminal reference already traversed these exact iterates.
    % Reapply the selection rule now that its support ceiling is known.
    init = cached.init;
    st.status = cached.status;
    for i = 1:numel(cached.points)
        st.iterations = cached.points(i);
        stopNow = observe(cached.theta{i},st.iterations,cached.sizes{i});
        if stopNow && i<numel(cached.points)
            st.status = 'validation';
            break
        end
    end
else
    if ~isempty(points)
        o.checkpoints = points;
        if capture, o.stopFcn = @remember; else, o.stopFcn = @observe; end
    end
    o.lambda1 = reg(1); o.lambda2 = reg(2); o.eta = reg(3);
    [theta,st] = SPLIT_train(data.X,data.y,o);
    init = st.initialization;
    if capture && ~isempty(points)
        sizes{end+1} = support(theta,st,data);
        rawTrace = struct('theta',{st.checkpointTheta},'points',st.checkpoints, ...
            'sizes',{sizes},'status',st.status,'init',init);
    end
    % A native stop can occur before the first checkpoint or between two.
    if isempty(trace) || trace(end).iteration~=st.iterations
        observe(theta,st.iterations,st);
    end
end
record = trace(best);
record.trace = trace;
record.start = start;
record.initialization = init;
record.budget = budget;
record.trial = id;
record.reg = reg;
record.steps = st.iterations;
record.status = st.status;
if data.limited, record.reusedSteps = double(reuse)*st.iterations; end

    function stop = remember(w,~,factors)
        sizes{end+1} = support(w,factors,data);
        stop = false;
    end

    function stop = observe(w,k,factors)
        if data.limited
            [w,counts,active] = restrictRows(w,factors,data);
            % Match compact inference, including rounding at decision ties.
            keep = true(size(w,1),1);
            keep(data.rows) = any(w(data.rows,:)~=0,2);
            scores = bsxfun(@plus,data.design(:,keep)*w(keep,:),data.offset);
        else
            scores = bsxfun(@plus,data.design*w,data.offset);
        end
        cut = calibrate(scores,data.truth,data.mu);
        [auc,acc] = split_metrics(data.truth,scores,cut);
        quality = acc;
        if isfinite(auc), quality = quality+auc; end
        row = struct('iteration',k,'auc',auc,'acc',acc,'score',quality,'threshold',cut);
        eligible = true;
        if data.limited
            if isfield(data,'ceiling'), eligible = all(counts<=data.ceiling); end
            if isfield(data,'floor')
                eligible = eligible && ~(auc<data.floor(1) || acc<data.floor(2));
            end
            row.counts = counts;
            row.active = active;
            row.eligible = eligible;
        end
        if isempty(trace), trace = row; else, trace(end+1) = row; end
        % Ineligible iterates can be logged, but cannot displace an
        % eligible one. Allow late shrinkage before starting patience.
        if best==0 || (data.limited && eligible && ~trace(best).eligible) || ...
                ((~data.limited || eligible==trace(best).eligible) && quality>trace(best).score)
            best = numel(trace);
            weights = w;
            stale = 0;
        else
            stale = stale+1;
        end
        stop = patience>0 && stale>=patience && (~data.limited || trace(best).eligible);
    end
end

function cut = calibrate(s,y,mu)
% Match the selector's accuracy rule. A tie keeps the first cut.
rules = [[0;-.1;.1;-.25;.25;-.5;.5;-.75;.75]*std(s,0,1); ...
         [.2;.4;.6;.8;1]*mu];
counts = zeros(size(rules,1),1);
for k = 1:numel(counts)
    counts(k) = nnz(bsxfun(@ge,s,rules(k,:))==(y>0));
end
[~,index] = max(counts);
cut = rules(index,:);
end

function o = options(o,seed,interval,cap)
if ~isstruct(o) || ~isscalar(o), error('tune:Options','Use a scalar options struct.'); end
if ~isfield(o,'starts'), o.starts = {'cold','ridge','lasso'}; end
if ~isfield(o,'seed'), o.seed = seed; end
if ~isfield(o,'cap'), o.cap = cap; end
if ~isfield(o,'trials'), o.trials = 0; end
if ~isfield(o,'patience'), o.patience = 2; end
if ~isfield(o,'guard'), o.guard = false; end
validateattributes(o.guard,{'logical'},{'scalar'});
validateattributes(o.seed,{'numeric'},{'real','scalar','integer','>=',0,'<=',2^32-992});
validateattributes(o.trials,{'numeric'},{'real','scalar','integer','>=',0,'<=',100});
validateattributes(o.patience,{'numeric'},{'real','scalar','finite','integer','nonnegative'});
validateattributes(o.cap,{'numeric'},{'real','scalar','finite','integer','positive'});
o.cap = double(o.cap);
if ~isfield(o,'screen'), o.screen = min(2*interval,o.cap); end
validateattributes(o.screen,{'numeric'},{'real','scalar','finite','integer','positive'});
if o.trials==1 || (o.trials>0 && o.screen>o.cap)
    error('tune:Trials','Use zero or at least two trials with screen <= cap.');
end
if ~isfield(o,'checkpoints')
    points = interval*2.^(0:5);
    o.checkpoints = points(points<o.cap);
end
if ~isempty(o.checkpoints)
    validateattributes(o.checkpoints,{'numeric'},{'vector','real','integer','positive','<=',o.cap});
    o.checkpoints = double(o.checkpoints(:).');
    if any(diff(o.checkpoints)<=0)
        error('tune:Checkpoints','Use strictly increasing checkpoint iterations.');
    end
end
if ~iscellstr(o.starts) || ~isrow(o.starts) || isempty(o.starts) || ...
        ~all(ismember(o.starts,{'cold','ridge','lasso'})) || ...
        numel(unique(o.starts))~=numel(o.starts)
    error('tune:Starts','Choose distinct starts from cold, ridge and lasso.');
end
end

function factors = propose(seed,scores)
% The helper only receives integers and validation scores. Python exits
% after each proposal. No external service, temporary file or database.
% Absolute script path keeps relative MATLAB and Octave search paths valid.
script = fullfile(fileparts(mfilename('fullpath')),'optuna_suggest.py');
if ispc
    prefix = ['python "' script '" '];
else
    q = char(39);
    script = strrep(script,q,[q '"' q '"' q]);
    prefix = ['python3 ' q script q ' '];
end
cmd = [prefix sprintf('%d',seed) sprintf(' %.17g',scores)];
[status,output] = system(cmd);
factors = sscanf(output,'%f').';
if status~=0 || numel(factors)~=3 || ~all(isfinite(factors) & factors>=.04 & factors<=4)
    error('tune:Optuna','Could not run optuna_suggest.py. Check Python and Optuna 4.5.0 on PATH.');
end
end

function checkLabels(Y,n,t)
if ~isnumeric(Y) || ~isreal(Y) || isempty(Y) || ~isequal(size(Y),[n t]) || ...
        any(Y(:)~=1 & Y(:)~=-1)
    error('tune:Labels','Supply aligned -1/+1 matrices with one column per task.');
end
end
