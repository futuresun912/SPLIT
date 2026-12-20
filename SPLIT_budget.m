function [model,report,fits] = SPLIT_budget(X,Y,V,Yv,budgets,tolerance)
%SPLIT_BUDGET Refit SPLIT1 at one or more original-column budgets.
%   [model,report] = SPLIT_budget(X,Y,V,Yv,budgets) takes training views
%   X and validation views V as aligned row cells. Y and Yv must contain
%   -1/+1 labels with one column per task. Jointly shuffle training rows
%   before fitting. Each integer budget keeps at least one column per view.
%
%   Use a scalar for a hard limit. For a vector, compare the best models
%   at each budget against the widest candidate on both validation metrics.
%   Choose the smallest eligible budget. Include the total original width
%   in the vector to compare against a refit with all columns. Optional
%   tolerance = [maxAUCLoss maxAccuracyLoss] defaults to [.005 .002].
%   If no task has two validation classes, use accuracy alone.
%
%   model.columns lists original columns in each view. SPLIT_predict takes
%   full or selected inputs. The third output, fits, stores the refitted
%   models in ascending budget order. See docs/TRADEOFF.md for examples.
%   See also SPLIT_sparse, SPLIT_performance.
restorePath = setup_SPLIT('core'); %#ok<NASGU>
if nargin<6, tolerance = [.005 .002]; end
if ~iscell(X) || ~isrow(X) || isempty(X) || ~iscell(V) || ~isequal(size(V),size(X))
    error('SPLIT:Views','Use matching row cells of training and validation views.');
end
width = cellfun('size',X,2);
views = numel(X);
d = sum(width);
if any(cellfun('size',V,2)~=width)
    error('SPLIT:Views','Each validation view must match its training width.');
end
for j = 1:views
    if ~isnumeric(V{j}) || ~isreal(V{j}) || ~ismatrix(V{j}) || ...
            size(V{j},1)~=size(V{1},1) || any(~isfinite(V{j}(:)))
        error('SPLIT:Views','Use aligned, finite real validation views.');
    end
end
if ~isnumeric(Y) || ~isreal(Y) || ~ismatrix(Y) || isempty(Y) || ...
        size(Y,1)<2 || size(Y,1)~=size(X{1},1) || any(abs(Y(:))~=1)
    error('SPLIT:Labels','Align -1/+1 labels with at least two training rows.');
end
if ~isnumeric(Yv) || ~isreal(Yv) || isempty(Yv) || ...
        ~isequal(size(Yv),[size(V{1},1) size(Y,2)]) || any(abs(Yv(:))~=1)
    error('SPLIT:Labels','Supply aligned -1/+1 validation targets.');
end
validateattributes(budgets,{'numeric'},{'real','vector','nonempty','finite', ...
    'integer','>=',views,'<=',d});
validateattributes(tolerance,{'numeric'},{'real','vector','numel',2,'finite','>=',0,'<=',1});
budgets = unique(full(double(budgets(:).')));
tolerance = full(double(tolerance(:).'));
Y = full(double(Y));

% Screen on training data only. Rank rows of the standardized SPLIT1
% product within each view, excluding its bias. Interleave the lists by
% relative rank so every prefix of length >= views represents every view.
Z = split_map(X,'basic');
T = size(Y,2);
params = struct('lambda1',1,'lambda2',10,'eta',10, ...
    'numK',min(d+views,max(1,round(.9*T))),'flagA',false,'flagB',true, ...
    'flagRho','line','nIter',15,'absTol',1e-5,'shared',true,'balance',true,'revive',true);
[w,screen] = SPLIT_train(repmat(Z,T,1),num2cell(Y,1).',params);
clear Z
edges = [0 cumsum(width)];
priority = zeros(d,1);
strength = zeros(d,1);
for j = 1:views
    rows = (edges(j)+1:edges(j+1)).';
    for t = 1:T
        strength(rows) = hypot(strength(rows),w(rows+j-1,t));
    end
    [~,order] = sortrows([-strength(rows) rows],[1 2]);
    priority(rows(order)) = (0:width(j)-1).'/width(j);
end
[~,order] = sortrows([priority (1:d).'],[1 2]);
report = struct('budgets',budgets,'tolerance',tolerance,'strength',strength, ...
    'order',order,'screenSteps',screen.iterations,'screenStatus',screen.status);
report.search = cell(1,numel(budgets));
report.validation = zeros(numel(budgets),2);
fits = cell(1,numel(budgets));
steps = screen.iterations;
for i = 1:numel(budgets)
    keep = false(d,1);
    keep(order(1:budgets(i))) = true;
    columns = cell(1,views);
    for j = 1:views
        columns{j} = find(keep(edges(j)+1:edges(j+1))).';
    end
    select = @(data) cellfun(@(x,c)x(:,c),data,columns,'UniformOutput',false);
    [m,r] = SPLIT_performance(select(X),Y,select(V),Yv,'compact');
    m.originalWidth = width;
    m.columns = columns;
    fits{i} = m;
    report.search{i} = r;
    winner = r.trace(r.selected);
    report.validation(i,:) = [winner.auc winner.acc];
    steps = steps+r.totalSteps;
end
required = report.validation(end,:) - tolerance;
if isnan(required(1))
    report.eligible = report.validation(:,2)>=required(2);
else
    report.eligible = all(bsxfun(@ge,report.validation,required),2);
end
report.selected = find(report.eligible,1);
report.totalSteps = steps;
model = fits{report.selected};
end
