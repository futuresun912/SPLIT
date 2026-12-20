function benchmark_SPLIT(originalFolder)
%BENCHMARK_SPLIT Compare equal iteration budgets on the same synthetic data.
% With no argument, time the current checkout alone. For a paired test,
% supply a separate, trusted checkout of ee28775 as originalFolder.
cwd = pwd;
oldPath = path;
oldRng = rng;
cleanup = onCleanup(@() restore(cwd,oldPath,oldRng)); %#ok<NASGU>
roots = {fileparts(fileparts(mfilename('fullpath')))};
names = {'current'};
if nargin && ~isempty(originalFolder)
    cd(originalFolder);
    assert(~strcmp(pwd,roots{1}),'Provide a separate original checkout.');
    roots = [{pwd},roots];
    names = [{'original'},names];
end

opts = struct('lambda1',1,'lambda2',20,'eta',1,'numK',4,'flagB',true, ...
    'flagRho','line','dbFlag',false,'absTol',0);
budget = 40;
for shared = [false true]
    [X,Y] = fixture(shared);
    for squared = [false true]
        opts.flagA = squared;
        fprintf('SPLIT%d shared=%d tasks=%d views=%d features=%d rows=%d..%d\n', ...
            1+squared,shared,size(X,1),size(X,2),sum(cellfun('size',X(1,:),2)), ...
            min(cellfun(@numel,Y)),max(cellfun(@numel,Y)));
        elapsed = zeros(numel(roots),3);
        for i = 1:numel(roots)
            % MATLAB searches the current directory before the path.
            cd(roots{i});
            addpath(fullfile(pwd,'utils'));
            clear SPLIT_train split_preproc prox_l1
            assert(strcmp(which('SPLIT_train'),fullfile(pwd,'SPLIT_train.m')));
            assert(strcmp(which('prox_l1'),fullfile(pwd,'utils','prox_l1.m')));
            o = opts;
            if shared && i == numel(roots), o.shared = true; end
            % Warm up and compare early iterates before any timing.
            o.nIter = 4;
            rng(17,'twister');
            [theta,s] = SPLIT_train(X,Y,o);
            if i == 1
                initial = theta;
                trajectory = s.Fval;
            else
                e = relative(theta,initial);
                f = relative(s.Fval,trajectory);
                fprintf('  Four-step relative errors: theta %.3g, objective history %.3g\n',e,f);
                % Allow roundoff from matrix products with different reductions.
                assert(max(e,f) < 1e-8,'Early iterates disagree with the release.');
            end

            o.nIter = budget;
            for j = 1:size(elapsed,2)
                rng(17,'twister');
                timer = tic;
                [theta,s] = SPLIT_train(X,Y,o);
                elapsed(i,j) = toc(timer);
                assert(numel(s.Fval) == budget,'Iteration budget changed.');
            end
            value = objective(X,Y,theta,s,o);
            assert(relative(s.Fval(end),value) < 1e-9,'Objective mismatch.');
            fprintf('  %s %d iterations, seconds %s, median %.6f s, objective %.9g\n', ...
                names{i},budget,mat2str(elapsed(i,:),6),median(elapsed(i,:)),value);
            if i == 1
                reference = theta;
                refValue = value;
            else
                fprintf('  Final relative errors: theta %.3g, objective %.3g. Median speedup %.3fx\n', ...
                    relative(theta,reference),relative(value,refValue), ...
                    median(elapsed(1,:))/median(elapsed(2,:)));
            end
        end
    end
end
end

function [X,Y] = fixture(shared)
rng(29,'twister');
width = [43 57 83 73];
T = 12;
X = cell(T,numel(width));
Y = cell(T,1);
truth = randn(sum(width),4)*randn(4,T);
for t = 1:T
    if shared && t > 1
        X(t,:) = X(1,:);
    else
        n = 192 + 3*(t-1);
        for v = 1:numel(width)
            X{t,v} = randn(n,width(v));
        end
    end
    Y{t} = 2*double([X{t,:}]*truth(:,t) >= 0)-1;
end
end

function value = objective(X,Y,theta,s,o)
% Recompute the release's loss and all penalties outside the timer.
if o.flagA
    value = o.lambda1*sum(s.A(:).^2)/2;
else
    value = o.lambda1*sum(abs(s.A(:)));
end
value = value + (o.lambda2*sum(s.B(:).^2)+o.eta*sum(s.H(:).^2))/2;
for t = 1:size(X,1)
    residual = [X{t,:}]*theta(:,t)/size(X,2)-Y{t};
    value = value + sum(residual.^2)/2;
end
end

function e = relative(x,y)
e = norm(x(:)-y(:))/max(1,norm(y(:)));
end

function restore(cwd,oldPath,oldRng)
cd(cwd);
path(oldPath);
rng(oldRng);
clear SPLIT_train split_preproc prox_l1
end
