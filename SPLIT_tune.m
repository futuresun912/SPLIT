function [model,report,models] = SPLIT_tune(base,L,Y,V,Yv,opts)
%SPLIT_TUNE Select an initialization, stopping point and penalties.
% Use the same training and validation rows as in SPLIT_select.
% L and V are aligned training and validation view cells. Labels are -1/+1.
% Use a balanced line-search model. Keep classic grid winners unchanged.
% Use SPLIT_predict with the returned model. No test data enter this call.
% By default, compare three starts using training data and validation AUC
% plus calibrated accuracy. Set opts.trials >= 2 to enable Optuna.
% report.final records one best checkpoint per fit. report.totalSteps sums
% all screening and final iterations. The third output holds each finalist.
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
final = struct([]);
models = {};
selected = 0;
for j = 1:n
    trials = 0;
    if opts.trials>0
        [~,best] = max([screen(2:end,j).score]);
        trials(2) = best; % Trial IDs start at zero.
    end
    for id = trials
        penalties = reg;
        if id>0, penalties = screen(id+1,j).reg; end
        [r,theta] = fitOne(data,solver,initial{j},opts.starts{j},penalties, ...
            opts.cap,id,opts.checkpoints,opts.patience);
        if isempty(final), final = r; else, final(end+1) = r; end %#ok<AGROW>
        fitted = base;
        fitted.theta = theta;
        fitted.threshold = r.threshold;
        fitted.start = r.start;
        fitted.iteration = r.iteration;
        fitted.params.lambda1 = penalties(1);
        fitted.params.lambda2 = penalties(2);
        fitted.params.eta = penalties(3);
        fitted.params.nIter = r.iteration;
        if nargout>2, models{end+1} = fitted; end %#ok<AGROW>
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
if ~isempty(screen), total = total+sum([screen.steps]); end
report = struct('options',opts,'proxies',proxies,'screen',screen, ...
    'final',final,'selected',selected,'validationHistory',history,'totalSteps',total);
end

function [record,weights] = fitOne(data,o,proxy,start,reg,budget,id,points,patience)
% The callback is local to this fit. It never becomes part of the model.
o.nIter = budget;
o.initTheta = proxy;
trace = struct([]);
best = 0;
stale = 0;
weights = [];
if ~isempty(points)
    o.checkpoints = points;
    o.stopFcn = @observe;
end
o.lambda1 = reg(1); o.lambda2 = reg(2); o.eta = reg(3);
[theta,st] = SPLIT_train(data.X,data.y,o);
init = st.initialization;
% A native stop can occur before the first checkpoint or between two.
if isempty(trace) || trace(end).iteration~=st.iterations
    observe(theta,st.iterations);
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

    function stop = observe(w,k)
        scores = bsxfun(@plus,data.design*w,data.offset);
        cut = calibrate(scores,data.truth,data.mu);
        [auc,acc] = split_metrics(data.truth,scores,cut);
        quality = acc;
        if isfinite(auc), quality = quality+auc; end
        row = struct('iteration',k,'auc',auc,'acc',acc,'score',quality,'threshold',cut);
        if isempty(trace), trace = row; else, trace(end+1) = row; end
        if best==0 || quality>trace(best).score
            best = numel(trace);
            weights = w;
            stale = 0;
        else
            stale = stale+1;
        end
        stop = patience>0 && stale>=patience;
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
