function test_split_budget
%TEST_SPLIT_BUDGET Original columns, compact inference and budget selection.
state = rng;
cleanup = onCleanup(@() rng(state)); %#ok<NASGU>
rng(7614,'twister');
X = {randn(48,7),randn(48,4),ones(48,1)};
Y = 2*double([X{1}(:,1),X{2}(:,4),X{1}(:,3)+X{2}(:,1)]>0)-1;
rows = @(i) cellfun(@(x)x(i,:),X,'UniformOutput',false);
tr = rows(1:30);
val = rows(31:42);
te = rows(43:48);
[model,q,models] = SPLIT_budget(tr,Y(1:30,:),val,Y(31:42,:),[9 12 3 9],[1 1]);
assert(isequal(q.budgets,[3 9 12]) && q.selected==1 && all(q.eligible));
assert(isequal(model,models{1}));
assert(isequal(sort(q.order),(1:12)'));
assert(isequal(cellfun(@numel,model.columns),[1 1 1]));
assert(isequal(cellfun(@numel,models{3}.columns),[7 4 1]));
for i = 1:3
    m = models{i};
    assert(sum(cellfun(@numel,m.columns))==q.budgets(i));
    assert(isequal(cellfun(@numel,m.columns),m.map.width));
    assert(isequal(m.originalWidth,[7 4 1]));
    if i>1
        for j = 1:numel(te)
            assert(all(ismember(models{i-1}.columns{j},m.columns{j})));
        end
    end
    [lab,scores] = SPLIT_predict(m,te);
    selected = cellfun(@(x,c)x(:,c),te,m.columns,'UniformOutput',false);
    [l2,s2] = SPLIT_predict(m,selected,'selected');
    assert(isequal(lab,l2) && isequal(scores,s2));
    altered = te;
    for j = 1:numel(te)
        altered{j}(:,setdiff(1:size(te{j},2),m.columns{j})) = NaN;
    end
    [l3,s3] = SPLIT_predict(m,altered);
    assert(isequal(lab,l3) && isequal(scores,s3));
    [~,v] = SPLIT_predict(m,val);
    [auc,acc] = split_metrics(Y(31:42,:),v,m.threshold);
    assert(isequaln([auc acc],q.validation(i,:)));
end
% Recompute eligibility from the two independent validation tolerances.
[chosen,b] = SPLIT_budget(tr,Y(1:30,:),val,Y(31:42,:),[12 3 9]);
floorAUC = b.validation(end,1)-.005;
floorACC = b.validation(end,2)-.002;
expected = b.validation(:,1)>=floorAUC & b.validation(:,2)>=floorACC;
assert(isequal(expected,b.eligible) && b.selected==find(expected,1));
assert(isequal(chosen.columns,models{b.selected}.columns));
% Budgeted predictors lack the tuning seed of a SPLIT_select fit.
try
    SPLIT_tune(chosen,tr,Y(1:30,:),val,Y(31:42,:));
    error('Test:ExpectedFailure','A refitted budget model is not a tuning base.');
catch err
    assert(strcmp(err.identifier,'tune:Base'));
end
% Force landmark inference even on systems selecting the basic fit above.
unit = models{2};
compact = @(data) cellfun(@(x,c)x(:,c),data,unit.columns,'UniformOutput',false);
[Z,unit.map] = split_map(compact(tr),'unit',12);
unit.theta = randn(sum(cellfun('size',Z,2)),3);
[labels,scores] = SPLIT_predict(unit,te);
[lab2,scores2] = SPLIT_predict(unit,compact(te),'selected');
assert(isequal(labels,lab2) && isequal(scores,scores2));
% A single budget is a hard constraint. A validation set with no negative
% examples selects by accuracy alone, without using the test partition.
[one,a] = SPLIT_budget(tr,Y(1:30,:),val,ones(12,3),9);
assert(all(isnan(a.validation(:,1))) && a.selected==1 && a.eligible);
assert(isequal(one.columns,models{2}.columns));
assert(isequal(a.order,q.order));
% The full-width candidate agrees with an independent compact search.
[full,r,control] = SPLIT_performance(tr,Y(1:30,:),val,Y(31:42,:),'compact');
assert(isequal(full.theta,models{end}.theta));
assert(r.totalSteps==q.search{end}.totalSteps);
assert(strcmp(control.map.name,'basic') && r.trace(r.reference).limit==0);
assert(numel(unique([r.trace.limit]))==2);
assert(all([r.trace.iteration]<=120));
reject(@() SPLIT_performance(tr,Y(1:30,:),val,Y(31:42,:),'bad'));
for bad = {[],0,2,2.4,NaN,[4 13],[4;Inf]}
    reject(@() SPLIT_budget(tr,Y(1:30,:),val,Y(31:42,:),bad{1}));
end
reject(@() SPLIT_budget(tr,Y(1:30,:),val,Y(31:42,:),6,[-.01 .01]));
reject(@() SPLIT_budget(tr,Y(1:30,:),val,Y(31:42,:),6,[0 0 0]));
reject(@() SPLIT_budget(tr,Y(1:30,:),val,zeros(12,3),6));
reject(@() SPLIT_budget(tr,Y(1:30,:),val(1:2),Y(31:42,:),6));
reject(@() SPLIT_predict(model,te,'selected'));
reject(@() SPLIT_predict(model,te(1:2)));
reject(@() SPLIT_predict(model,{te{1}(:,1),te{2},te{3}}));
disp('SPLIT budget refit checks passed.');
end

function reject(f)
caught = false;
try
    f();
catch
    caught = true;
end
assert(caught,'A malformed budget or input should fail.');
end
